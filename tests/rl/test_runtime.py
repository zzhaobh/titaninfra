"""Tests for ``titaninfra.rl.runtime.monarch`` (P2 synchronous Monarch RL runtime).

Executable specification for the runtime seam behind the landed
:class:`titaninfra.rl.trainer.RLTrainer` facade. The facade stays synchronous
and heavy-backend-free; everything heavy (Monarch proc meshes, the thin actor
spawns, one private event loop, the synchronous controller transaction) lives
in this module, which the facade's default runtime factory imports lazily.

Pinned public surface:

* ``build_runtime(config, hf_ckpt_path=None, **seams) -> MonarchRuntime`` —
  the facade calls it exactly once per run as ``build_runtime(config,
  hf_ckpt_path)``. The keyword-only seams mirror ``MonarchRuntime`` and are
  internal test hooks, not a user plugin API (same policy as
  ``RLTrainer.runtime_factory``).
* ``MonarchRuntime(config, hf_ckpt_path=None, *, device_ids=None,
  spawn_rollout_mesh=None, spawn_gpu_meshes=None, setup_elastic_env=None,
  controller_factory=None, loop=None)`` — construction provisions eagerly:
  rollout CPU mesh, GPU meshes planned from ``device_ids`` (the keyword seam,
  else ``resources.device_ids``, else the zero-based range), torch-elastic env
  on the GPU meshes, the three thin actors (trainer and generator first —
  the rollout actor receives the generator actor handle as a spawn keyword,
  which Monarch ships out-of-band as a remote reference), then the explicit
  bring-up (trainer ``initialize`` fan-out, generator ``start`` fan-out) and
  finally the SyncController. The rollout mesh is one ActorMesh with
  ``resources.rollout_workers`` procs; the controller's rollout seam is a
  ``RolloutGroupRouter`` that routes each group id to exactly one rank
  (``index % rollout_workers``) with ``run_group.call_one``. The real
  spawn path reuses upstream ``torchtitan.rl.actors.monarch.provisioning``
  (``PerHostProvisioner`` / ``spawn_cpu_procs`` / the Config-free mesh spawn)
  and ``...torch_elastic.setup_torch_elastic_env``; the controller is
  ``titaninfra.rl.scheduling.controller.SyncController`` driven through thin endpoint
  adapters that honor Monarch's messaging shapes: ``.call`` fans out and
  awaits to a ``ValueMesh`` (the trainer seam keeps the full-rank fan-out and
  unwraps rank 0 via ``.get(0)``), while the generator seam addresses a
  deterministic rank-0 slice with ``call_one`` and the rollout router
  addresses one deterministic rank per group; both hand the controller bare
  domain values. No TitanRL Controller copy: no
  ``torchtitan.rl.actors.system`` / ``torchtitan.rl.controller`` /
  ``torchtitan.rl.trainer`` imports.
* ``run_step(samples)`` — synchronous bridge onto the runtime's single event
  loop; returns the controller's :class:`StepResult` verbatim and propagates a
  controller exception unchanged (same instance). Calls from different
  threads are strictly serialized. After ``close()`` it raises
  ``RuntimeError``.
* ``close()`` — synchronous, idempotent. Drains the actors consumers-first
  (rollout worker, then generator, then trainer), then stops every mesh
  through :func:`stop_meshes`. A failing actor close or mesh stop is isolated
  (logged, recorded) and never prevents the remaining teardown; ``close()``
  itself does not raise teardown errors. Both the constructor's provisioning
  wait and the whole teardown are bounded by
  ``resources.startup_timeout_seconds`` /
  ``resources.shutdown_timeout_seconds`` (one overall budget each, never a
  per-actor/per-mesh timeout): a wedged phase is cancelled and recorded with
  its phase name, and mesh cleanup is still invoked afterwards.
* ``plan_device_ids(total_gpus, device_ids=None) -> list[str]`` — pure
  planner: no CUDA queries, no environment reads. ``device_ids=None`` plans
  the zero-based ``"0".."total_gpus-1"`` range; an explicit list (e.g.
  ``["1", "2", "3"]`` to keep GPU 0 off the run) is taken in order. Raises
  ``ValueError`` on bad input.
* ``stop_meshes(meshes, *, deadline=None)`` — coroutine; idempotent
  best-effort teardown of every mesh. A single mesh's failure is isolated:
  all meshes are still stopped, and the ``(mesh, exception)`` pairs are
  returned, never raised. With ``deadline`` (absolute loop time) each
  ``mesh.stop()`` is bounded by the remaining budget; a stop that cannot
  finish in time is recorded as a failure and the rest are still attempted.
* ``TrainerServiceFactory(config, hf_ckpt_path)`` — frozen, picklable factory
  shipped as the multi-rank ``TrainerActor`` spawn argument; every rank
  unpickles it and builds its own ``RLTrainerService`` through ``.build()``.
* Joint resume: after ``trainer.initialize`` the runtime reads
  ``TrainerActor.resume_state.call()`` and unwraps rank 0's record
  (``{"policy_version": N, "data_cursor": ..., "step_serial": ...,
  "totals": ...}``) into ``runtime.initial_state``. ``N == 0`` proceeds as a
  fresh run; ``N > 0`` replays the committed weights onto the generator —
  ``pause(mode="wait", clear_cache=True)`` -> ``publish_weights(N)`` ->
  ``generator.restore(N, receipt)`` — with no ``train`` call and no replay of
  earlier steps, then hands the same record to the controller factory as the
  keyword ``initial_state``. The trainer seam also exposes
  ``save_checkpoint(state, optimizer_updated=...)`` and ``resume_state()``
  (rank-0 ValueMesh unwrap); ``release_unused_memory()`` fans out to every
  trainer rank and likewise unwraps rank 0's mapping verbatim; the generator
  seam exposes ``restore(version, receipt)`` returning the service's evidence
  verbatim.

Scope contract: fakes here record calls and return canned values; nothing
spawns a real mesh, touches CUDA, or starts vLLM. The reserved remote
acceptance for the real spawn path (case id ``P2-MONARCH-SPAWN-SMOKE``) runs
on the GPU dev node; it is guarded statically in the last section of this
file.
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib
import importlib.util
import inspect
import pickle
import threading
import time
from ast import Import, ImportFrom, parse
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import (
    ColocatedGPUConfig,
    DisjointGPUConfig,
    ExpertReplayConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    GRPOConfig,
    RLConfig,
    RLDiagnosticsConfig,
    RLGeneratorConfig,
    RolloutConfig,
    ScheduleMode,
    StabilityConfig,
    SyncConfig,
    VLLMWeightConfig,
)
from titaninfra.rl.runtime.actors import (  # noqa: F401  (landed; spawn targets)
    EnvironmentActor,
    GeneratorActor,
    RolloutWorkerActor,
    TrainerActor,
)
from titaninfra.rl.runtime.monarch import (
    EnvironmentActorFactory,
    GeneratorServiceFactory,
    MonarchRuntime,
    RolloutServiceFactory,
    TrainerServiceFactory,
    _default_generator_server_spec,
    _resolve_renderer_family,
    _TrainerServiceAdapter,
    _validate_renderer_family,
    _with_renderer_stop_policy,
    build_runtime,
    plan_device_ids,
    stop_meshes,
)
from titaninfra.rl.scheduling.controller import RunState, StepResult, SyncController
from titaninfra.rl.services.rollout_router import RolloutGroupRouter
from titaninfra.rl.services.trainer import RLTrainerService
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
_HF_CKPT_PATH = "/nonexistent/pinned-hf-snapshot"

# Rank-0 resume records the trainer unpickles from its checkpoint mirror. The
# runtime branches on ``policy_version``: 0 is a fresh run, N > 0 replays the
# committed weights onto the generator without any training.
_FRESH_RESUME_STATE = {
    "policy_version": 0,
    "data_cursor": 0,
    "step_serial": 0,
    "totals": {"accepted": 0, "excluded": 0, "pending": 0},
}
_RESUME_STATE_N3 = {
    "policy_version": 3,
    "data_cursor": 12,
    "step_serial": 3,
    "totals": {"accepted": 24, "excluded": 2, "pending": 0},
}

_DATASET_PATH = "titaninfra.config:ArithmeticDatasetConfig"
_ROLLOUT_FN_PATH = "examples.rl.math_env:rollout"
_REWARD_FN_PATH = "examples.rl.math_env:reward"


@pytest.fixture(autouse=True)
def _fake_gpu_allocation(monkeypatch):
    """Isolate fake mesh ordinals from the host's launch mask."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def _run(coro):
    """Run one coroutine in a fresh loop (repo convention; no pytest-asyncio)."""
    return asyncio.run(coro)


def _committed_result(version: int = 1) -> StepResult:
    return StepResult(
        state=RunState.COMMITTED,
        committed_version=version,
        accepted=_GROUP_SIZE * _NUM_PROMPTS,
        excluded=0,
        pending=0,
        optimizer_updated=True,
        error=None,
    )


def _make_config(
    *,
    trainer_gpus: int = 2,
    generator_gpus: int = 1,
    rollout_workers: int = 1,
    max_concurrent_rollouts: int = 8,
    resources: ColocatedGPUConfig | DisjointGPUConfig | None = None,
    generator: RLGeneratorConfig | None = None,
    environment: FunctionEnvConfig | None = None,
) -> RLConfig:
    """Minimal valid P2 recipe with parametrized Monarch resources.

    ``rollout_workers`` defaults to 1 (the facade's real recipe); the runtime
    routes any N >= 1 across one rollout mesh.
    """
    return RLConfig(
        model=make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B"),
        train=make_test_train_config(
            steps=2,
            global_batch_size=_GROUP_SIZE * _NUM_PROMPTS,
            seq_len=2048,
            dump_folder="/nonexistent/outputs",
            ckpt_interval=1,
        ),
        algorithm=GRPOConfig(
            group_size=_GROUP_SIZE,
            num_prompts_per_step=_NUM_PROMPTS,
            clip_epsilon=0.2,
            kl_coef=0.0,
            normalize_advantage=True,
            advantage_epsilon=1e-6,
            loss_reduction="token_mean",
            # Ordinary fake generator responses contain no routed experts.
            expert_replay=ExpertReplayConfig(enabled=False),
        ),
        environment=environment
        or FunctionEnvConfig(
            dataset=_DATASET_PATH,
            rollout_fn=_ROLLOUT_FN_PATH,
            max_turns=1,
            timeout_seconds=30,
        ),
        rubric=FunctionRubricConfig(fn=_REWARD_FN_PATH),
        rollout=RolloutConfig(
            temperature=1,
            top_p=1,
            top_k=0,
            max_prompt_tokens=1024,
            max_response_tokens=256,
            logprobs_mode="processed_logprobs",
            seed=42,
        ),
        resources=resources or DisjointGPUConfig(
            trainer_gpus=trainer_gpus,
            generator_gpus=generator_gpus,
            rollout_workers=rollout_workers,
            max_concurrent_rollouts=max_concurrent_rollouts,
        ),
        generator=generator
        or RLGeneratorConfig(
            base_url="http://127.0.0.1:18090",
            stop_token_ids=(163586,),
            policy_version=0,
            expected_weight_version="default",
            seed=42,
        ),
        weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
        schedule=SyncConfig(),
        stability=StabilityConfig(
            mode="strict_native",
            max_abs_logprob_diff=0.1,
            max_k3_kl=0.01,
        ),
    )


# ---------------------------------------------------------------------------
# Fakes: record calls, return canned values verbatim, raise canned exceptions
# ---------------------------------------------------------------------------


class _FakeValueMesh:
    """Stand-in for monarch's ``ValueMesh``: one slot per actor rank.

    ``endpoint.call`` awaits to this even for a single-actor mesh; rank 0's
    value is what the trainer seam unwraps.
    """

    def __init__(self, values):
        self._values = list(values)

    def get(self, rank: int):
        return self._values[rank]

    def values(self):
        return iter(self._values)

    def __repr__(self) -> str:
        return f"_FakeValueMesh({self._values!r})"


def _verification(version, receipt=None, *, restore=False):
    return WeightVerification(
        policy_version=version,
        previous_policy_version=0 if restore else version - 1,
        weight_version=str(version),
        checksum_count=1,
        changed=1,
        unchanged=0,
        changed_keys=("weight",),
        added=(),
        removed=(),
    )


def _restore_verification(version, receipt):
    return _verification(version, receipt, restore=True)


class _Endpoint:
    """Stand-in for a Monarch actor endpoint with real mesh semantics.

    ``call`` returns a :class:`_FakeValueMesh` with one slot per actor (never
    a bare value); ``call_one`` requires a single-actor mesh and returns the
    bare result. ``returns`` may be a callable invoked with the call args, so
    versioned fakes (e.g. ``expected_version + 1``) stay deterministic. With
    ``hang=True`` the endpoint records the call and then blocks until
    cancelled, modelling a wedged actor (e.g. DCP load stalled inline);
    ``cancels`` counts the cancellations the endpoint observed.
    """

    def __init__(self, events, label, *, returns=None, error=None, num_actors=1, hang=False):
        self._events = events
        self._label = label
        self._returns = returns
        self._error = error
        self._num_actors = num_actors
        self._hang = hang
        self.cancels = 0
        self.calls: list = []
        self.results: list = []

    def _result(self, args, kwargs):
        if callable(self._returns):
            return self._returns(*args, **kwargs)
        return self._returns

    async def _maybe_hang(self):
        if not self._hang:
            return
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancels += 1
            raise

    async def call(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        self._events.append(self._label)
        await self._maybe_hang()
        if self._error is not None:
            raise self._error
        value = self._result(args, kwargs)
        self.results.append(value)
        return _FakeValueMesh([value] * self._num_actors)

    async def call_one(self, *args, **kwargs):
        assert self._num_actors == 1, (
            f"{self._label}: call_one requires a single-actor mesh ({self._num_actors} actors); use a rank-0 slice"
        )
        self.calls.append((args, kwargs))
        self._events.append(self._label)
        await self._maybe_hang()
        if self._error is not None:
            raise self._error
        value = self._result(args, kwargs)
        self.results.append(value)
        return value


def _publish_receipt(version, rank=0, *, num_generators=1):
    from titaninfra.rl.services.trainer import WeightPublishReceipt

    return WeightPublishReceipt(
        policy_version=version, weight_version=str(version), backend="nccl",
        num_parameters=1, sender_rank=rank, timings={"send_weights_s": float(rank)},
        num_generators=num_generators,
    )


class _PublishEndpoint(_Endpoint):
    def __init__(self, events, label, *, num_actors, num_generators):
        super().__init__(events, label, num_actors=num_actors)
        self._num_generators = num_generators

    async def call(self, version):
        await super().call(version)
        receipts = [
            _publish_receipt(version, rank, num_generators=self._num_generators) for rank in range(self._num_actors)
        ]
        return _FakeValueMesh(receipts)


class _FakeActor:
    """Mirrors the thin actor surface the runtime adapts into controller services.

    ``flatten``/``slice`` return the actor itself: the fake is single-actor,
    so its rank-0 slice is itself and ``call_one`` stays legal.
    """

    def __init__(
        self,
        events,
        name,
        *,
        train_result=0,
        close_error=None,
        num_actors=1,
        num_generators=1,
        resume_state=None,
        restore_result=None,
    ):
        self.train = _Endpoint(events, f"{name}.train", returns=train_result, num_actors=num_actors)
        self.publish_weights = _PublishEndpoint(
            events, f"{name}.publish_weights", num_actors=num_actors, num_generators=num_generators,
        )
        self.save_checkpoint = _Endpoint(events, f"{name}.save_checkpoint", num_actors=num_actors)
        self.resume_state = _Endpoint(events, f"{name}.resume_state", returns=resume_state, num_actors=num_actors)
        self.run_group = _Endpoint(events, f"{name}.run_group", returns=None)
        self.pause = _Endpoint(events, f"{name}.pause")
        self.hibernate = _Endpoint(events, f"{name}.hibernate")
        self.wake_for_publish = _Endpoint(events, f"{name}.wake_for_publish")
        self.complete_wakeup = _Endpoint(events, f"{name}.complete_wakeup")
        self.verify_and_resume = _Endpoint(events, f"{name}.verify_and_resume", returns=_verification)
        self.restore = _Endpoint(
            events, f"{name}.restore",
            returns=restore_result if restore_result is not None else _restore_verification,
        )
        self.probe = _Endpoint(
            events, f"{name}.probe", returns=lambda version: _make_completion(f"{name}-probe-v{version}", version)
        )
        self.initialize = _Endpoint(events, f"{name}.initialize", num_actors=num_actors)
        self.start = _Endpoint(events, f"{name}.start")
        self.close = _Endpoint(events, f"{name}.close", error=close_error, num_actors=num_actors)

    def flatten(self, dimension: str) -> _FakeActor:
        return self

    def slice(self, **coords: int) -> _FakeActor:
        return self


class _RankRunGroupEndpoint:
    """One rollout rank's ``run_group`` endpoint (``call_one`` only)."""

    def __init__(self, events, rank):
        self._events = events
        self.rank = rank
        self.calls: list = []
        self.call_invocations = 0

    async def call_one(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        self._events.append(f"rollout_worker[{self.rank}].run_group")
        sample, group_id, group_size, policy_version = args
        return RolloutGroup(
            group_id=group_id,
            sample_id=sample.sample_id,
            rollouts=tuple(
                Rollout(
                    sample_id=sample.sample_id,
                    policy_version=policy_version,
                    status=RolloutStatus.COMPLETED,
                    turns=(),
                )
                for _ in range(group_size)
            ),
        )

    async def call(self, *args, **kwargs):
        self.call_invocations += 1
        raise AssertionError("data-plane run_group must never fan out with .call()")


class _RankSlice:
    def __init__(self, events, rank):
        self.run_group = _RankRunGroupEndpoint(events, rank)


class _FakeRolloutMeshActor:
    """Multi-rank rollout actor handle: deterministic rank slices by index."""

    def __init__(self, events, *, ranks: int):
        self._events = events
        self.ranks = [_RankSlice(events, rank) for rank in range(ranks)]
        self.close = _Endpoint(events, "rollout_worker.close", num_actors=ranks)
        self.flatten_calls: list[str] = []
        self.slice_calls: list[int] = []

    def flatten(self, dimension: str) -> _FakeRolloutMeshActor:
        self.flatten_calls.append(dimension)
        return self

    def slice(self, *, rank: int) -> _RankSlice:
        self.slice_calls.append(rank)
        return self.ranks[rank]


class _EnvSessionEndpoint:
    """One environment rank's session endpoint: records calls, returns None."""

    def __init__(self):
        self.calls: list = []

    async def call_one(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return None


class _EnvRankHandle:
    def __init__(self):
        self.start_session = _EnvSessionEndpoint()
        self.step_session = _EnvSessionEndpoint()
        self.close_session = _EnvSessionEndpoint()


class _FakeEnvironmentMesh:
    """Multi-rank environment actor handle with real rank slices."""

    def __init__(self, ranks: int):
        self.ranks = [_EnvRankHandle() for _ in range(ranks)]
        self.flatten_calls: list[str] = []
        self.slice_calls: list[int] = []

    def flatten(self, dimension: str) -> _FakeEnvironmentMesh:
        self.flatten_calls.append(dimension)
        return self

    def slice(self, *, rank: int) -> _EnvRankHandle:
        self.slice_calls.append(rank)
        return self.ranks[rank]


class _FakeProcMesh:
    """Records spawns and stops; returns the pre-seeded fake actors."""

    def __init__(self, events, label, *, actors=None, stop_error=None):
        self._events = events
        self.label = label
        self._actors = dict(actors or {})
        self._stop_error = stop_error
        self.spawns: list = []
        self.stop_calls = 0

    def spawn(self, name, cls, *args, **kwargs):
        self.spawns.append((name, cls, args, kwargs))
        self._events.append(f"spawn:{name}")
        if name not in self._actors:
            raise AssertionError(f"fake mesh {self.label!r} has no seeded actor {name!r}")
        return self._actors[name]

    async def stop(self, reason: str = "stopped by client") -> None:
        self.stop_calls += 1
        self._events.append(f"stop:{self.label}")
        if self._stop_error is not None:
            raise self._stop_error


class _FakeController:
    """Records run_step calls; canned result/error or a custom async body."""

    def __init__(self, events, *, result=None, error=None, body=None):
        self._events = events
        self._result = result
        self._error = error
        self._body = body
        self.run_step_calls: list = []
        self.inflight = 0
        self.max_inflight = 0
        self.observed_loops: list = []
        self.observed_threads: list = []
        self.freeze_step_calls: list = []

    async def run_step(self, samples):
        self.run_step_calls.append(samples)
        self._events.append("controller.run_step")
        self.observed_loops.append(asyncio.get_running_loop())
        self.observed_threads.append(threading.get_ident())
        if self._body is not None:
            return await self._body(self, samples)
        if self._error is not None:
            raise self._error
        return self._result

    async def freeze_step(self, samples):
        self.freeze_step_calls.append(tuple(samples))
        self._events.append("controller.freeze_step")
        return self._result


class _KwargsRecordingController(_FakeController):
    """Fake that also accepts and records the ``include_groups`` bridge kwarg.

    Used where the test drives the opt-in paths; the legacy ``_FakeController``
    above deliberately keeps the old signature to prove the disabled/default
    paths never pass the kwarg.
    """

    def __init__(self, events, **kwargs):
        super().__init__(events, **kwargs)
        self.run_step_include_groups: list = []
        self.freeze_step_include_groups: list = []

    async def run_step(self, samples, *, include_groups=False):
        self.run_step_include_groups.append(include_groups)
        return await super().run_step(samples)

    async def freeze_step(self, samples, *, include_groups=False):
        self.freeze_step_include_groups.append(include_groups)
        return await super().freeze_step(samples)


@dataclasses.dataclass
class _Seams:
    """Bundle of recording fakes plus the seam kwargs to inject."""

    events: list
    controller: _FakeController
    captured: dict
    rollout_mesh: _FakeProcMesh
    trainer_mesh: _FakeProcMesh
    generator_mesh: _FakeProcMesh
    generator_meshes: list[_FakeProcMesh]
    environment_mesh: _FakeProcMesh
    rollout_actor: _FakeActor
    trainer_actor: _FakeActor
    generator_actor: _FakeActor
    generator_actors: list[_FakeActor]
    environment_actor: _FakeActor
    cpu_calls: list
    env_cpu_calls: list
    gpu_calls: list
    elastic_calls: list
    kwargs: dict


def _make_seams(
    config: RLConfig,
    *,
    device_ids=("1", "2", "3"),
    train_result=8,
    rollout_result=None,
    resume_state=None,
    restore_result=None,
    controller_result=None,
    controller_error=None,
    controller_body=None,
    controller_factory_override=None,
    generator_close_error=None,
    mesh_stop_error=None,
    rollout_actor=None,
) -> _Seams:
    events: list = []
    rollout_actor = rollout_actor if rollout_actor is not None else _FakeActor(events, "rollout_worker")
    # The trainer is a multi-rank mesh sized by resources.trainer_gpus: its
    # endpoints return a ValueMesh with one slot per rank, all ranks answering
    # the same version (upstream's "all ranks return the same result" case).
    trainer_actor = _FakeActor(
        events,
        "trainer",
        train_result=train_result,
        num_actors=config.resources.trainer_gpus,
        num_generators=config.resources.generator_gpus,
        resume_state=_FRESH_RESUME_STATE if resume_state is None else resume_state,
    )
    generator_actors: list[_FakeActor] = []
    generator_meshes: list[_FakeProcMesh] = []
    for index in range(config.resources.generator_gpus):
        name = "generator" if config.resources.generator_gpus == 1 else f"generator_{index}"
        actor = _FakeActor(
            events,
            name,
            close_error=generator_close_error,
            restore_result=restore_result,
        )
        generator_actors.append(actor)
        generator_meshes.append(_FakeProcMesh(events, name, actors={name: actor}))
    generator_actor = generator_actors[0]
    generator_mesh = generator_meshes[0]
    # The environment actor exists only in actor mode; the fakes are seeded
    # either way so inline tests can assert it was never spawned.
    environment_actor = _FakeActor(events, "environment")
    environment_mesh = _FakeProcMesh(events, "environment", actors={"environment": environment_actor})
    rollout_mesh = _FakeProcMesh(events, "rollout", actors={"rollout_worker": rollout_actor})
    trainer_mesh = _FakeProcMesh(events, "trainer", actors={"trainer": trainer_actor}, stop_error=mesh_stop_error)
    if rollout_result is not None and hasattr(rollout_actor, "run_group"):
        rollout_actor.run_group._returns = rollout_result
    controller = _FakeController(events, result=controller_result, error=controller_error, body=controller_body)
    captured: dict = {}
    cpu_calls: list = []
    env_cpu_calls: list = []
    gpu_calls: list = []
    elastic_calls: list = []

    def spawn_rollout_mesh(num_workers):
        events.append(("cpu", num_workers))
        cpu_calls.append(num_workers)
        return rollout_mesh

    def spawn_env_mesh(num_workers):
        events.append(("env-cpu", num_workers))
        env_cpu_calls.append(num_workers)
        return environment_mesh

    def spawn_gpu_meshes(ids):
        events.append(("gpu", tuple(ids)))
        gpu_calls.append(list(ids))
        return trainer_mesh, generator_meshes

    async def setup_elastic_env(mesh):
        events.append(f"elastic:{mesh.label}")
        elastic_calls.append(mesh)

    def controller_factory(
        rollout_service,
        trainer_service,
        generator_service,
        algorithm,
        *,
        initial_state=None,
        schedule=ScheduleMode.STATIC_DISJOINT,
        max_policy_age=None,
    ):
        events.append("controller")
        captured["rollout"] = rollout_service
        captured["trainer"] = trainer_service
        captured["generator"] = generator_service
        captured["algorithm"] = algorithm
        captured["initial_state"] = initial_state
        captured["schedule"] = schedule
        captured["max_policy_age"] = max_policy_age
        return controller

    kwargs = dict(
        device_ids=device_ids,
        spawn_rollout_mesh=spawn_rollout_mesh,
        spawn_env_mesh=spawn_env_mesh,
        spawn_gpu_meshes=spawn_gpu_meshes,
        setup_elastic_env=setup_elastic_env,
        controller_factory=controller_factory_override or controller_factory,
    )
    return _Seams(
        events=events,
        controller=controller,
        captured=captured,
        rollout_mesh=rollout_mesh,
        trainer_mesh=trainer_mesh,
        generator_mesh=generator_mesh,
        generator_meshes=generator_meshes,
        environment_mesh=environment_mesh,
        rollout_actor=rollout_actor,
        trainer_actor=trainer_actor,
        generator_actor=generator_actor,
        generator_actors=generator_actors,
        environment_actor=environment_actor,
        cpu_calls=cpu_calls,
        env_cpu_calls=env_cpu_calls,
        gpu_calls=gpu_calls,
        elastic_calls=elastic_calls,
        kwargs=kwargs,
    )


def _make_runtime(config: RLConfig, seams: _Seams, hf_ckpt_path=_HF_CKPT_PATH, **overrides):
    kwargs = dict(seams.kwargs)
    kwargs.update(overrides)
    return MonarchRuntime(config, hf_ckpt_path, **kwargs)


# ---------------------------------------------------------------------------
# plan_device_ids: pure device planning
# ---------------------------------------------------------------------------


def test_kimi_model_family_resolves_to_native_template_family():
    assert _resolve_renderer_family(_make_config()) == "kimi_vl"


def test_renderer_family_mapping_rejects_mismatch_and_unknown_models():
    with pytest.raises(ValueError, match="does not match"):
        _validate_renderer_family("kimi_k2_7", "other")
    with pytest.raises(NotImplementedError, match="no pure-Python template mapping"):
        _validate_renderer_family("unknown", "kimi_vl")


def test_renderer_stop_policy_is_derived_or_checked():
    renderer = SimpleNamespace(stop_token_ids=(163586,))
    configured = _make_config().generator_for_replica()
    assert _with_renderer_stop_policy(configured, renderer) is configured

    empty = configured.model_copy(update={"stop_token_ids": ()})
    assert _with_renderer_stop_policy(empty, renderer).stop_token_ids == (163586,)

    conflicting = configured.model_copy(update={"stop_token_ids": (1,)})
    with pytest.raises(ValueError, match="conflict"):
        _with_renderer_stop_policy(conflicting, renderer)


def test_generator_factory_rejects_renderer_mismatch_before_spawn():
    with pytest.raises(ValueError, match="does not match"):
        GeneratorServiceFactory(
            vllm_config=_make_config().generator_for_replica(),
            hf_ckpt_path=_HF_CKPT_PATH,
            model_family="kimi_k2_7",
            renderer_family="other",
            server_command=("vllm",),
            server_port=18090,
        )


def test_generator_factory_build_wires_native_parser_and_stop_policy(monkeypatch):
    import titaninfra.rl.runtime.monarch as runtime_module
    import titaninfra.rl.services.generator as generator_module
    from titaninfra.rl.runtime import actors as monarch_module

    def detokenize(token_ids):
        return "text"

    def parse_completion(token_ids, finish_reason):
        return {"role": "assistant", "content": "text"}

    renderer = SimpleNamespace(
        stop_token_ids=(163586,),
        detokenize=detokenize,
        parse_completion=parse_completion,
    )
    renderer_calls = []
    monkeypatch.setattr(
        runtime_module,
        "_build_renderer",
        lambda path, **kwargs: renderer_calls.append((path, kwargs)) or renderer,
    )

    class _Service:
        def __init__(self, config, *, detokenize, parse_completion, expert_replay=None, weights=None, final_version=None):
            self.config = config
            self.detokenize = detokenize
            self.parse_completion = parse_completion
            self.expert_replay = expert_replay

    class _Server:
        def __init__(self, command, *, port, env, readiness_timeout_seconds=600.0):
            self.command = command
            self.port = port
            self.env = env
            self.readiness_timeout_seconds = readiness_timeout_seconds

    monkeypatch.setattr(generator_module, "GeneratorService", _Service)
    monkeypatch.setattr(monarch_module, "VLLMServerProcess", _Server)
    config = _make_config().generator_for_replica().model_copy(update={"stop_token_ids": ()})
    factory = GeneratorServiceFactory(
        vllm_config=config,
        hf_ckpt_path=_HF_CKPT_PATH,
        model_family="kimi_k2_7",
        renderer_family="kimi_vl",
        server_command=("vllm", "serve"),
        server_port=18090,
        readiness_timeout_seconds=1800.0,
        replica_index=2,
        device_id="6",
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6")
    monkeypatch.setattr(runtime_module, "_cuda_device_count", lambda: 1)

    service, server = factory.build()
    assert server.env["CUDA_VISIBLE_DEVICES"] == "6"

    assert service.config.stop_token_ids == (163586,)
    assert service.detokenize is detokenize
    assert service.parse_completion is parse_completion
    assert service.expert_replay is None
    assert renderer_calls == [
        (
            _HF_CKPT_PATH,
            {"model_family": "kimi_k2_7", "renderer_family": "kimi_vl"},
        )
    ]
    assert server.command == ["vllm", "serve"]
    assert server.port == 18090
    assert server.readiness_timeout_seconds == 1800.0


def test_generator_factory_forwards_readiness_timeout_to_the_server(monkeypatch):
    """The inner vLLM readiness wait follows the recipe's startup budget.

    A cold FlashInfer MoE JIT build needs minutes before the server answers
    its readiness probe, so the inner deadline must not be shorter than the
    declared runtime construction budget.
    """
    import titaninfra.rl.runtime.monarch as runtime_module
    import titaninfra.rl.services.generator as generator_module
    from titaninfra.rl.runtime import actors as monarch_module

    monkeypatch.setattr(
        runtime_module,
        "_build_renderer",
        lambda path, **kwargs: SimpleNamespace(
            stop_token_ids=(),
            detokenize=lambda token_ids: "text",
            parse_completion=lambda token_ids, finish_reason: {
                "role": "assistant",
                "content": "text",
            },
        ),
    )

    class _Service:
        def __init__(self, config, *, detokenize, parse_completion, expert_replay=None, weights=None, final_version=None):
            self.config = config

    class _Server:
        def __init__(self, command, *, port, env, readiness_timeout_seconds=600.0):
            self.readiness_timeout_seconds = readiness_timeout_seconds

    monkeypatch.setattr(generator_module, "GeneratorService", _Service)
    monkeypatch.setattr(monarch_module, "VLLMServerProcess", _Server)
    factory = GeneratorServiceFactory(
        vllm_config=_make_config().generator_for_replica().model_copy(update={"stop_token_ids": ()}),
        hf_ckpt_path=_HF_CKPT_PATH,
        model_family="kimi_k2_7",
        renderer_family="kimi_vl",
        server_command=("vllm", "serve"),
        server_port=18090,
        readiness_timeout_seconds=1800.0,
    )

    _, server = factory.build()

    assert server.readiness_timeout_seconds == 1800.0


def test_generator_factory_forwards_expert_replay_spec_to_service(monkeypatch):
    import titaninfra.rl.runtime.monarch as runtime_module
    import titaninfra.rl.services.generator as generator_module
    from titaninfra.rl.runtime import actors as monarch_module

    renderer = SimpleNamespace(
        stop_token_ids=(163586,),
        detokenize=lambda token_ids: "text",
        parse_completion=lambda token_ids, finish_reason: {"role": "assistant", "content": "text"},
    )
    monkeypatch.setattr(runtime_module, "_build_renderer", lambda path, **kwargs: renderer)

    class _Service:
        def __init__(self, config, *, detokenize, parse_completion, expert_replay=None, weights=None, final_version=None):
            self.expert_replay = expert_replay

    class _Server:
        def __init__(self, command, *, port, env, readiness_timeout_seconds=600.0):
            pass

    monkeypatch.setattr(generator_module, "GeneratorService", _Service)
    monkeypatch.setattr(monarch_module, "VLLMServerProcess", _Server)
    spec = ExpertReplayConfig(enabled=True, record_artifacts=True)
    factory = GeneratorServiceFactory(
        vllm_config=_make_config().generator_for_replica(),
        hf_ckpt_path=_HF_CKPT_PATH,
        model_family="kimi_k2_7",
        renderer_family="kimi_vl",
        server_command=("vllm", "serve"),
        server_port=18090,
        expert_replay=spec,
    )

    service, _ = factory.build()

    assert service.expert_replay is spec


def test_generator_factory_rejects_a_non_config_expert_replay_spec():
    with pytest.raises(ValueError, match="expert_replay"):
        GeneratorServiceFactory(
            vllm_config=_make_config().generator_for_replica(),
            hf_ckpt_path=_HF_CKPT_PATH,
            model_family="kimi_k2_7",
            renderer_family="kimi_vl",
            server_command=("vllm",),
            server_port=18090,
            expert_replay="not-a-config",
        )


def test_runtime_forwards_expert_replay_spec_to_generator_factory():
    spec = ExpertReplayConfig(enabled=True)
    config = _enable_expert_replay(_make_config(), spec)
    seams = _make_seams(config)
    runtime = _make_runtime(config, seams)

    _, _, args, _ = seams.generator_mesh.spawns[0]
    factory = args[0]
    assert factory.expert_replay is config.algorithm.expert_replay
    assert factory.kernel_binding is None

    runtime.close()


@pytest.mark.parametrize("fused", [False, True])
def test_qwen3_generator_rechecks_recipe_after_spawn(monkeypatch, fused):
    from tests.rl.test_qwen3_chat_renderer import _chat_config
    from titaninfra.config import FusedSwiGLU, KernelConfig
    from titaninfra.rl.runtime import monarch

    config = _chat_config()
    if fused:
        config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    renderer = SimpleNamespace(stop_token_ids=config.generator.stop_token_ids, detokenize=str, parse_completion=str)
    monkeypatch.setattr(monarch, "_qwen3_chat_renderer", lambda _: renderer)
    seams = _make_seams(config, device_ids=("1", "2"))
    runtime = _make_runtime(config, seams)
    try:
        _, _, args, _ = seams.generator_mesh.spawns[0]
        factory = pickle.loads(pickle.dumps(args[0]))
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", factory.device_id)
        monkeypatch.setattr(monarch, "_cuda_device_count", lambda: 1)
        service, _ = factory.build()
        payload = service._generate_client._build_payload("request", [1], 4)
        assert payload["sampling_params"]["temperature"] == config.generator.temperature
        assert (service._kernel_binding is not None) == fused

        assert factory.qwen3_request.replica is not factory.vllm_config
        with pytest.raises(ValueError, match="Qwen3"):
            dataclasses.replace(factory, qwen3_request=None).build()
        command = factory.server_command
        for change in (
            {"temperature": 0.75},
            {"temperature": True},  # True == 1.0
            {"base_url": "http://127.0.0.1:18093"},
            {"stop_token_ids": ()},
        ):
            with pytest.raises(ValueError):
                dataclasses.replace(factory, vllm_config=factory.vllm_config.model_copy(update=change)).build()
        with pytest.raises(ValueError):
            dataclasses.replace(factory, server_port=factory.server_port + 1).build()
        with pytest.raises(ValueError):
            dataclasses.replace(
                factory, server_command=tuple("raw_logprobs" if x == "processed_logprobs" else x for x in command)
            ).build()
        if fused:
            with pytest.raises(ValueError):
                dataclasses.replace(factory, server_command=command[:-2], kernel_binding=None).build()
    finally:
        runtime.close()


def test_runtime_delivers_the_requested_worker_and_verifier_together(monkeypatch):
    from titaninfra.config import FusedSwiGLU, KernelConfig
    from titaninfra.rl.backends.vllm.qwen3_swiglu import WORKER_CLS
    from titaninfra.rl.runtime import actors, monarch
    from titaninfra.rl.services import generator
    from titaninfra.rl.services.generator_kernels import GeneratorKernelBinding

    config = _make_config().model_copy(update={"model": make_test_model_config(name="qwen3/0.6B")})
    config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    # Isolate private transport. Public recipe admission and renderer support
    # remain separate gates and are not exercised by the fake actor mesh.
    monkeypatch.setattr("titaninfra.config.rl.validate_rl_kernel_overrides", lambda *_: None)
    monkeypatch.setitem(monarch._MODEL_TEMPLATE_FAMILIES, "qwen3", "qwen3")
    monkeypatch.setattr(monarch, "_resolve_renderer_family", lambda _: "qwen3")
    monkeypatch.setattr(monarch, "_qwen3_chat_renderer", lambda _: None)
    monkeypatch.setattr("titaninfra.rl.numerics.verify_qwen3_worker", lambda *_: None)
    seams = _make_seams(config)
    runtime = _make_runtime(config, seams)
    try:
        _, _, args, _ = seams.generator_mesh.spawns[0]
        factory = pickle.loads(pickle.dumps(args[0]))
        assert factory.kernel_binding == GeneratorKernelBinding.from_config(config)
        assert factory.server_command[-2:] == ("--worker-cls", WORKER_CLS)
        with pytest.raises(ValueError, match="kernel"):
            dataclasses.replace(factory, kernel_binding=None)
        with pytest.raises(ValueError, match="kernel"):
            dataclasses.replace(factory, server_command=factory.server_command[:-2])
        with pytest.raises(ValueError, match="kernel"):
            dataclasses.replace(factory, kernel_binding=object())
        for option in ("--worker-cls", "--worker_cls"):
            with pytest.raises(ValueError, match="kernel"):
                dataclasses.replace(
                    factory, kernel_binding=None, server_command=(*factory.server_command[:-2], f"{option}={WORKER_CLS}")
                )
            with pytest.raises(ValueError, match="kernel"):
                dataclasses.replace(factory, server_command=(*factory.server_command[:-2], f"{option}=other",
                                                               *factory.server_command[-2:]))
        renderer = SimpleNamespace(stop_token_ids=(163586,), detokenize=str, parse_completion=str)
        monkeypatch.setattr(monarch, "_build_renderer", lambda *args, **kwargs: renderer)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", factory.device_id)
        monkeypatch.setattr(monarch, "_cuda_device_count", lambda: 1)
        monkeypatch.setattr(actors, "VLLMServerProcess", lambda *args, **kwargs: None)
        monkeypatch.setattr(generator, "GeneratorService", lambda config, **kwargs: kwargs)
        service, _ = factory.build()
        assert service["kernel_binding"] is factory.kernel_binding
    finally:
        runtime.close()


def test_runtime_forwards_the_startup_budget_to_the_generator_readiness_wait():
    """The inner vLLM readiness wait must not expire before the outer budget.

    The Kimi recipe declares an 1800-second startup budget; the spawned
    server's own readiness wait has to cover the same span, otherwise a
    cold FlashInfer MoE JIT build aborts a server that is still booting.
    """
    config = _with_budgets(_make_config(), startup=1800.0)
    seams = _make_seams(config)
    runtime = _make_runtime(config, seams)

    _, _, args, _ = seams.generator_mesh.spawns[0]
    factory = args[0]
    assert factory.readiness_timeout_seconds == 1800.0

    runtime.close()


def test_plan_device_ids_defaults_to_zero_based_range():
    assert plan_device_ids(4) == ["0", "1", "2", "3"]
    assert plan_device_ids(1) == ["0"]


def test_plan_device_ids_explicit_list_takes_order_and_skips_gpu0():
    explicit = ["1", "2", "3", "7"]
    assert plan_device_ids(3, explicit) == ["1", "2", "3"]
    assert plan_device_ids(4, ["3", "2", "1", "0"]) == ["3", "2", "1", "0"]
    assert explicit == ["1", "2", "3", "7"]  # input not mutated


def test_plan_device_ids_does_not_read_environment(monkeypatch):
    """Purity pin: planning must not consult CUDA_VISIBLE_DEVICES or CUDA."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,8")
    monkeypatch.setenv("ZE_AFFINITY_MASK", "7,8")
    assert plan_device_ids(2) == ["0", "1"]
    assert plan_device_ids(2, ["1", "2"]) == ["1", "2"]


@pytest.mark.parametrize(
    "args",
    [
        (0,),
        (-1,),
        (True,),
        (3, ["1", "2"]),
        (2, []),
        (2, ["1", ""]),
        (2, [1, 2]),
        (2, ["1", None]),
        (2, ["1", "1"]),
        (2, ["1", "01"]),
        (2, ["1", "GPU-abc"]),
        (2, "12"),
    ],
    ids=[
        "zero",
        "negative",
        "bool-total",
        "too-few-explicit",
        "empty-explicit",
        "blank-entry",
        "non-string-entry",
        "none-entry",
        "duplicates",
        "noncanonical-ordinal",
        "nonnumeric",
        "bare-string",
    ],
)
def test_plan_device_ids_rejects_bad_input(args):
    with pytest.raises(ValueError):
        plan_device_ids(*args)


def test_plan_device_ids_signature():
    params = list(inspect.signature(plan_device_ids).parameters)
    assert params == ["total_gpus", "device_ids"]


# ---------------------------------------------------------------------------
# stop_meshes: idempotent teardown, single-mesh error isolation
# ---------------------------------------------------------------------------


def _fake_meshes(events, labels, *, fail_label=None, error=None):
    meshes = []
    for label in labels:
        meshes.append(_FakeProcMesh(events, label, stop_error=error if label == fail_label else None))
    return meshes


def test_stop_meshes_stops_every_mesh_once_and_returns_no_failures():
    events: list = []
    meshes = _fake_meshes(events, ["rollout", "generator", "trainer"])
    failures = _run(stop_meshes(meshes))
    assert failures == []
    assert [m.stop_calls for m in meshes] == [1, 1, 1]
    assert events == ["stop:rollout", "stop:generator", "stop:trainer"]


def test_stop_meshes_isolates_a_single_mesh_failure():
    events: list = []
    boom = RuntimeError("trainer mesh wedged")
    meshes = _fake_meshes(events, ["rollout", "generator", "trainer"], fail_label="trainer", error=boom)
    failures = _run(stop_meshes(meshes))
    assert [m.stop_calls for m in meshes] == [1, 1, 1]
    assert [(mesh.label, exc) for mesh, exc in failures] == [("trainer", boom)]
    assert failures[0][1] is boom  # recorded verbatim, not wrapped


def test_stop_meshes_is_idempotent_across_calls():
    events: list = []
    meshes = _fake_meshes(events, ["rollout", "trainer"])
    first = _run(stop_meshes(meshes))
    second = _run(stop_meshes(meshes))
    assert first == [] and second == []
    assert [m.stop_calls for m in meshes] == [1, 1]
    assert events == ["stop:rollout", "stop:trainer"]


def test_stop_meshes_accepts_empty_iterable():
    assert _run(stop_meshes([])) == []


def test_stop_meshes_signature():
    params = list(inspect.signature(stop_meshes).parameters)
    assert params == ["meshes", "deadline"]
    assert inspect.iscoroutinefunction(stop_meshes)


class _HangingProcMesh:
    """A mesh whose ``stop()`` records the attempt and never completes."""

    def __init__(self, events, label):
        self._events = events
        self.label = label
        self.stop_calls = 0

    async def stop(self, reason: str = "stopped by client") -> None:
        self.stop_calls += 1
        self._events.append(f"stop:{self.label}")
        await asyncio.Event().wait()


def test_stop_meshes_with_deadline_times_out_a_hanging_mesh_and_attempts_the_rest():
    events: list = []
    meshes = [_HangingProcMesh(events, label) for label in ("rollout", "generator", "trainer")]
    loop = asyncio.new_event_loop()
    started = time.monotonic()
    try:
        failures = loop.run_until_complete(stop_meshes(meshes, deadline=loop.time() + 0.05))
    finally:
        loop.close()
    elapsed = time.monotonic() - started

    # Every mesh was attempted exactly once within one budget, the hanging
    # stop was abandoned at the deadline, and the failures are recorded (never
    # raised) so teardown can continue.
    assert elapsed < 1.0
    assert [mesh.stop_calls for mesh in meshes] == [1, 1, 1]
    assert events == ["stop:rollout", "stop:generator", "stop:trainer"]
    assert len(failures) == 3
    assert all(isinstance(exc, TimeoutError) for _, exc in failures)


def test_stop_meshes_without_deadline_keeps_the_legacy_unbounded_contract():
    events: list = []
    meshes = _fake_meshes(events, ["rollout", "trainer"])
    failures = _run(stop_meshes(meshes))
    assert failures == []
    assert [m.stop_calls for m in meshes] == [1, 1]


# ---------------------------------------------------------------------------
# build_runtime / MonarchRuntime construction contract
# ---------------------------------------------------------------------------


def test_build_runtime_signature_matches_facade_call():
    params = list(inspect.signature(build_runtime).parameters)
    assert params[:2] == ["config", "hf_ckpt_path"], "the facade calls build_runtime(config, hf_ckpt_path) positionally"
    assert inspect.signature(build_runtime).parameters["hf_ckpt_path"].default is None


def test_build_runtime_forwards_seams_and_returns_runtime():
    config = _make_config()
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = build_runtime(config, _HF_CKPT_PATH, **seams.kwargs)
    assert isinstance(runtime, MonarchRuntime)
    assert seams.cpu_calls == [config.resources.rollout_workers]
    assert runtime is not None


def test_runtime_constructor_rejects_bad_config_and_ckpt_path():
    config = _make_config()
    seams = _make_seams(config)
    with pytest.raises(TypeError):
        MonarchRuntime("not-a-config", _HF_CKPT_PATH, **seams.kwargs)
    with pytest.raises(TypeError):
        MonarchRuntime(config, 123, **seams.kwargs)


# ---------------------------------------------------------------------------
# Provisioning through fakes: mesh spawn parameters and ordering
# ---------------------------------------------------------------------------


def test_construction_provisions_meshes_elastic_actors_controller_in_order():
    config = _make_config(trainer_gpus=2, generator_gpus=1, rollout_workers=1)
    seams = _make_seams(config, controller_result=_committed_result(1))
    _make_runtime(config, seams)
    assert seams.events == [
        ("cpu", 1),
        ("gpu", ("1", "2", "3")),
        "elastic:trainer",
        "elastic:generator",
        "spawn:trainer",
        "spawn:generator",
        "spawn:rollout_worker",
        "trainer.initialize",
        "trainer.resume_state",
        "generator.start",
        "controller",
    ]


def test_multi_worker_rollout_spawns_one_mesh_and_routes_each_group_by_rank():
    config = _make_config(trainer_gpus=2, generator_gpus=1, rollout_workers=3)
    actor_events: list = []
    rollout_actor = _FakeRolloutMeshActor(actor_events, ranks=3)
    seams = _make_seams(
        config,
        controller_result=_committed_result(1),
        rollout_actor=rollout_actor,
    )
    runtime = _make_runtime(config, seams)

    # One CPU ActorMesh with N procs, and exactly one actor spawn: multi-worker
    # rollout never becomes one mesh (or one actor) per rank.
    assert seams.cpu_calls == [3]
    assert [name for name, _, _, _ in seams.rollout_mesh.spawns] == ["rollout_worker"]
    _, actor_cls, _, rollout_kwargs = seams.rollout_mesh.spawns[0]
    assert actor_cls is RolloutWorkerActor
    assert rollout_kwargs["generator"] is seams.generator_actor

    # The controller receives the router over rank slices built once at
    # construction.
    router = seams.captured["rollout"]
    assert isinstance(router, RolloutGroupRouter)
    assert router.workers == 3
    assert rollout_actor.flatten_calls == ["rank", "rank", "rank"]
    assert rollout_actor.slice_calls == [0, 1, 2]

    sample = Sample(sample_id="s-1", messages=({"role": "user", "content": "hi"},))
    group = _run(router.run_group(sample, "g1-2", 1, 0))
    assert group.group_id == "g1-2"
    assert [len(rank.run_group.calls) for rank in rollout_actor.ranks] == [0, 0, 1]
    assert rollout_actor.ranks[2].run_group.calls[0][0] == (sample, "g1-2", 1, 0)
    # No rank endpoint ever took the data-plane fan-out path.
    assert [rank.run_group.call_invocations for rank in rollout_actor.ranks] == [0, 0, 0]

    runtime.close()
    # Teardown keeps the mesh-wide close fan-out and one mesh stop.
    assert len(rollout_actor.close.calls) == 1
    assert actor_events.count("rollout_worker.close") == 1
    assert seams.rollout_mesh.stop_calls == 1


# ---------------------------------------------------------------------------
# Joint resume: rank-0 resume record -> optional weight replay -> controller
# ---------------------------------------------------------------------------


def test_channel_plan_worker_with_sampled_only_digest_middleware():
    config = _make_config()
    full, _, _ = _default_generator_server_spec(config, _HF_CKPT_PATH)
    assert "--middleware" not in full
    weights = config.weights.model_copy(update={"verification_mode": "sampled"})
    sampled, _, _ = _default_generator_server_spec(
        config.model_copy(update={"weights": weights}), _HF_CKPT_PATH
    )
    module = "titaninfra.rl.backends.vllm.digest_extension"
    assert full[-2:] == ("--worker-extension-cls", f"{module}.DigestWorker")
    assert sampled == full + ("--middleware", f"{module}.digest_middleware")


def test_legacy_explicit_replay_opt_out_disables_prefix_caching():
    command, _, env = _default_generator_server_spec(_make_config(), _HF_CKPT_PATH)

    assert "--disable-prefix-caching" in command
    assert "--enable-prefix-caching" not in command
    assert dict(env)["VLLM_SERVER_DEV_MODE"] == "1"


def _enable_expert_replay(config: RLConfig, spec: ExpertReplayConfig) -> RLConfig:
    algorithm = config.algorithm.model_copy(update={"expert_replay": spec})
    generator = config.generator.model_copy(update={"enable_prefix_caching": True})
    return config.model_copy(update={"algorithm": algorithm, "generator": generator})


@pytest.mark.parametrize("explicit", [True, False])
def test_expert_replay_enabled_derives_return_routed_experts_server_flag(explicit):
    if explicit:
        config = _enable_expert_replay(_make_config(), ExpertReplayConfig(enabled=True))
    else:
        payload = _make_config().model_dump()
        del payload["algorithm"]["expert_replay"]
        del payload["generator"]["enable_prefix_caching"]
        config = RLConfig.model_validate(payload)
    assert config.algorithm.expert_replay.enabled

    command, _, _ = _default_generator_server_spec(config, _HF_CKPT_PATH)

    assert "--enable-return-routed-experts" in command
    assert "--enable-prefix-caching" in command
    assert "--disable-prefix-caching" not in command


def test_expert_replay_disabled_changes_no_server_flags():
    base_command, _, _ = _default_generator_server_spec(_make_config(), _HF_CKPT_PATH)
    config = _make_config().model_copy(
        update={
            "algorithm": _make_config().algorithm.model_copy(
                update={"expert_replay": ExpertReplayConfig(enabled=False)}
            )
        }
    )

    command, _, _ = _default_generator_server_spec(config, _HF_CKPT_PATH)

    assert "--enable-return-routed-experts" not in command
    assert command == base_command


def test_default_generator_uses_configured_context_length():
    config = _make_config()
    generator = config.generator.model_copy(update={"max_model_len": 4096})
    config = _make_config(generator=generator)

    command, _, _ = _default_generator_server_spec(config, _HF_CKPT_PATH)

    assert command[command.index("--max-model-len") + 1] == "4096"


def test_default_generator_context_default_remains_2048():
    command, _, _ = _default_generator_server_spec(_make_config(), _HF_CKPT_PATH)

    assert command[command.index("--max-model-len") + 1] == "2048"


def test_runtime_forwards_bounded_group_concurrency_to_real_controller():
    config = _make_config()
    resources = config.resources.model_copy(
        update={"max_concurrent_rollout_groups": 2}
    )
    config = config.model_copy(update={"resources": resources})
    seams = _make_seams(config)
    captured = {}

    def controller_factory(
        rollout,
        trainer,
        generator,
        algorithm,
        *,
        initial_state=None,
        max_concurrent_rollout_groups=1,
    ):
        captured["max_concurrent_rollout_groups"] = max_concurrent_rollout_groups
        return seams.controller

    seams.kwargs["controller_factory"] = controller_factory
    runtime = _make_runtime(config, seams)
    assert captured["max_concurrent_rollout_groups"] == 2
    runtime.close()


def test_rollout_factory_forwards_prompt_budget(monkeypatch):
    from titaninfra.rl.runtime import monarch as runtime_module
    from titaninfra.rl.services import rollout as rollout_module

    captured = {}

    class _Service:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(rollout_module, "RolloutService", _Service)
    monkeypatch.setattr(runtime_module, "_build_renderer", lambda *args, **kwargs: object())
    monkeypatch.setattr(runtime_module, "_resolve_trusted_path", lambda *args, **kwargs: object())

    config = _make_config()
    RolloutServiceFactory(config, _HF_CKPT_PATH).build(generator=object())

    assert captured["max_prompt_tokens"] == config.rollout.max_prompt_tokens


# ---------------------------------------------------------------------------
# RolloutServiceFactory message-environment wiring
# ---------------------------------------------------------------------------

_MESSAGE_FACTORY_PATH = "titaninfra.rl.environments.message:LocalToolEnv"


def _message_environment(**overrides):
    from titaninfra.config import MessageEnvironmentConfig

    kwargs = dict(
        dataset=_DATASET_PATH,
        factory=_MESSAGE_FACTORY_PATH,
        max_context_tokens=1536,
        timeout_seconds=30,
    )
    kwargs.update(overrides)
    return MessageEnvironmentConfig(**kwargs)


def test_rollout_factory_message_path_resolves_real_environment_factory(monkeypatch):
    from titaninfra.rl.environments.message import LocalToolEnv
    from titaninfra.rl.runtime import monarch as runtime_module
    from titaninfra.rl.services import rollout as rollout_module

    captured = {}

    class _Service:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured.update(kwargs)

    monkeypatch.setattr(rollout_module, "RolloutService", _Service)
    monkeypatch.setattr(runtime_module, "_build_renderer", lambda *args, **kwargs: object())

    config = _make_config(environment=_message_environment())
    RolloutServiceFactory(config, _HF_CKPT_PATH).build(generator=object())

    # The trusted factory path resolves to the real callable; the message
    # branch passes no rollout_fn (positional arg 2) and wires the message
    # config through.
    assert captured["environment_factory"] is LocalToolEnv
    assert captured["args"][2] is None
    assert captured["config"] is config.environment
    assert captured["max_prompt_tokens"] == config.rollout.max_prompt_tokens
    assert captured["max_concurrent_rollouts"] == config.resources.max_concurrent_rollouts


def test_rollout_factory_message_path_never_resolves_rollout_fn(monkeypatch):
    from titaninfra.rl.runtime import monarch as runtime_module
    from titaninfra.rl.services import rollout as rollout_module

    captured = {}
    resolved = []

    class _Service:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    def _tracking_resolve(path, *, what):
        resolved.append(what)
        return object()

    monkeypatch.setattr(rollout_module, "RolloutService", _Service)
    monkeypatch.setattr(runtime_module, "_build_renderer", lambda *args, **kwargs: object())
    monkeypatch.setattr(runtime_module, "_resolve_trusted_path", _tracking_resolve)

    config = _make_config(environment=_message_environment())
    RolloutServiceFactory(config, _HF_CKPT_PATH).build(generator=object())

    assert "environment.factory" in resolved
    assert "rubric.fn" in resolved
    assert "environment.rollout_fn" not in resolved


def test_rollout_factory_legacy_path_keeps_rollout_fn_without_environment_factory(monkeypatch):
    from titaninfra.rl.runtime import monarch as runtime_module
    from titaninfra.rl.services import rollout as rollout_module

    captured = {}
    resolved = []

    class _Service:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured.update(kwargs)

    def _tracking_resolve(path, *, what):
        resolved.append(what)
        return object()

    monkeypatch.setattr(rollout_module, "RolloutService", _Service)
    monkeypatch.setattr(runtime_module, "_build_renderer", lambda *args, **kwargs: object())
    monkeypatch.setattr(runtime_module, "_resolve_trusted_path", _tracking_resolve)

    config = _make_config()
    RolloutServiceFactory(config, _HF_CKPT_PATH).build(generator=object())

    assert "environment.rollout_fn" in resolved
    assert "environment.factory" not in resolved
    assert captured["args"][2] is not None
    assert captured.get("environment_factory") is None
    # The legacy path keeps its original resolution order: rollout_fn first,
    # rubric.fn second.
    assert resolved.index("environment.rollout_fn") < resolved.index("rubric.fn")


# ---------------------------------------------------------------------------
# Actor environment mode: env mesh/actor lifecycle and adapter selection
# ---------------------------------------------------------------------------


def _actor_environment(**overrides):
    from titaninfra.config import ActorEnvironmentConfig

    kwargs = dict(
        dataset=_DATASET_PATH,
        factory=_MESSAGE_FACTORY_PATH,
        max_context_tokens=1536,
        timeout_seconds=30,
        workers=1,
    )
    kwargs.update(overrides)
    return ActorEnvironmentConfig(**kwargs)


def test_actor_mode_construction_spawns_env_mesh_and_actor_before_rollout():
    config = _make_config(environment=_actor_environment())
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)

    assert seams.events == [
        ("cpu", 1),
        ("env-cpu", 1),
        ("gpu", ("1", "2", "3")),
        "elastic:trainer",
        "elastic:generator",
        "spawn:trainer",
        "spawn:generator",
        "spawn:environment",
        "spawn:rollout_worker",
        "trainer.initialize",
        "trainer.resume_state",
        "generator.start",
        "controller",
    ]
    # The env CPU mesh is sized by the config's environment workers.
    assert seams.env_cpu_calls == [1]

    # The env actor spawns on the env mesh with the picklable factory.
    assert [name for name, _, _, _ in seams.environment_mesh.spawns] == ["environment"]
    _, actor_cls, args, _ = seams.environment_mesh.spawns[0]
    assert actor_cls is EnvironmentActor
    (factory,) = args
    assert isinstance(factory, EnvironmentActorFactory)
    assert pickle.loads(pickle.dumps(factory)) == factory

    # The rollout actor receives the environment handle as a spawn keyword,
    # exactly like the generator handle, plus the configured worker count.
    _, _, _, rollout_kwargs = seams.rollout_mesh.spawns[0]
    assert rollout_kwargs["environment"] is seams.environment_actor
    assert rollout_kwargs["environment_workers"] == 1
    runtime.close()


@pytest.mark.parametrize(
    ("global_pool", "logging", "expected"),
    [
        (True, {}, False),
        (True, {"metrics": {"enabled": True}}, False),
        (True, {"diagnostics": {"resources": {"enabled": True}}}, False),
        (True, {"diagnostics": {"resources": {"enabled": True, "vllm_scrape": True}}}, True),
        (True, {"rl": {"record_rollouts": True}}, True),
        (True, {"rl": {"rollout_parquet": True}, "metrics": {"enabled": False}}, True),
        (True, {"enabled": False, "rl": {"record_rollouts": True, "rollout_parquet": True}}, False),
        (False, {"rl": {"record_rollouts": True}}, False),
    ],
)
def test_pool_credit_evidence_uses_effective_diagnostics(global_pool, logging, expected):
    config = _make_config().model_copy(
        update={"resources": {"global_rollout_pool": global_pool}, "train": {"logging": logging}}
    )
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)
    try:
        kwargs = seams.rollout_mesh.spawns[0][3]
        assert kwargs.get("trace_credits", False) is expected
        assert kwargs.get("log_sessions", True) is logging.get("enabled", True)
    finally:
        runtime.close()


def test_inline_mode_spawns_no_environment_mesh_and_passes_no_handle():
    config = _make_config()
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)

    assert seams.env_cpu_calls == []
    assert seams.environment_mesh.spawns == []
    _, _, _, rollout_kwargs = seams.rollout_mesh.spawns[0]
    assert "environment" not in rollout_kwargs
    assert "environment_workers" not in rollout_kwargs

    runtime.close()
    assert "environment.close" not in seams.events
    assert "stop:environment" not in seams.events


def test_actor_mode_spawns_the_configured_environment_workers_and_injects_the_count():
    config = _make_config(environment=_actor_environment(workers=2))
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)

    # The env mesh is sized by config.environment.workers, and the same
    # explicit count crosses the spawn boundary to the rollout actor.
    assert seams.env_cpu_calls == [2]
    _, actor_cls, _, rollout_kwargs = seams.rollout_mesh.spawns[0]
    assert actor_cls is RolloutWorkerActor
    assert rollout_kwargs["environment"] is seams.environment_actor
    assert rollout_kwargs["environment_workers"] == 2
    runtime.close()


def test_captured_environment_worker_count_builds_two_real_lease_ranks():
    config = _make_config(environment=_actor_environment(workers=2))
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)
    _, actor_cls, _, rollout_kwargs = seams.rollout_mesh.spawns[0]

    # Build the real actor class from the runtime's captured spawn kwargs:
    # the injected count must be accepted and reach the session client.
    env_handle = _FakeEnvironmentMesh(2)
    received: dict = {}

    class _Factory:
        def build(self, *, generator, environment):
            received["environment"] = environment
            return SimpleNamespace(run_group=None, close=None)

    actor_cls(_Factory(), **{**rollout_kwargs, "environment": env_handle})
    client = received["environment"]

    async def exercise():
        await client.start_session("s-1", None)
        await client.start_session("s-2", None)

    asyncio.run(exercise())
    assert env_handle.slice_calls == [0, 1]
    assert [len(rank.start_session.calls) for rank in env_handle.ranks] == [1, 1]
    runtime.close()


def _expected_actor_teardown_events():
    return [
        "rollout_worker.close",
        "environment.close",
        "generator.close",
        "trainer.close",
        "stop:rollout",
        "stop:environment",
        "stop:generator",
        "stop:trainer",
    ]


def test_actor_mode_close_orders_environment_between_rollout_and_generator():
    config = _make_config(environment=_actor_environment())
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)
    baseline = len(seams.events)
    runtime.close()
    assert seams.events[baseline:] == _expected_actor_teardown_events()
    # Idempotent: a second close changes nothing.
    runtime.close()
    assert seams.events[baseline:] == _expected_actor_teardown_events()
    assert len(seams.environment_actor.close.calls) == 1
    assert seams.environment_mesh.stop_calls == 1


def test_actor_mode_provisioning_failure_after_env_spawn_still_cleans_up():
    config = _make_config(environment=_actor_environment())
    seams = _make_seams(config)
    # The rollout spawn wedges after the env actor is already up: the abort
    # teardown must still close the env actor and stop its mesh exactly once.
    seams.rollout_mesh._actors.clear()  # noqa: SLF001  (fake mesh internals)

    with pytest.raises(AssertionError, match="no seeded actor"):
        _make_runtime(config, seams)

    assert len(seams.environment_actor.close.calls) == 1
    # The rollout actor never spawned, so there was nothing of it to close.
    assert seams.rollout_actor.close.calls == []
    for mesh in (
        seams.rollout_mesh,
        seams.environment_mesh,
        seams.generator_mesh,
        seams.trainer_mesh,
    ):
        assert mesh.stop_calls == 1


def test_environment_actor_factory_is_frozen_picklable_and_resolves_in_the_worker(monkeypatch):
    from titaninfra.rl.runtime import monarch as runtime_module
    from titaninfra.rl.services.environment import EnvironmentSessionService

    config = _make_config(environment=_actor_environment())
    factory = EnvironmentActorFactory(config)
    clone = pickle.loads(pickle.dumps(factory))
    assert clone == factory
    assert clone is not factory
    with pytest.raises(dataclasses.FrozenInstanceError):
        factory.config = None

    resolved = []

    def sentinel_env_factory():
        raise AssertionError("the resolved environment factory is never called here")

    def _tracking_resolve(path, *, what):
        resolved.append((what, path))
        return sentinel_env_factory

    monkeypatch.setattr(runtime_module, "_resolve_trusted_path", _tracking_resolve)
    service = factory.build()
    assert isinstance(service, EnvironmentSessionService)
    # The trusted environment.factory resolves here — on the env worker —
    # never in the rollout worker.
    assert resolved == [("environment.factory", _MESSAGE_FACTORY_PATH)]
    assert service._factory is sentinel_env_factory  # noqa: SLF001


def test_environment_actor_factory_rejects_a_non_actor_environment():
    with pytest.raises(ValueError, match="ActorEnvironmentConfig"):
        EnvironmentActorFactory(_make_config())


def test_rollout_factory_actor_mode_wires_actor_message_env_without_resolving_factory(monkeypatch):
    from titaninfra.rl.environments.actor import ActorMessageEnv

    captured, resolved = _capture_service_construction(monkeypatch, track_resolver=True)
    config = _make_config(environment=_actor_environment())
    client = object()  # the shared _EnvironmentClient stand-in
    RolloutServiceFactory(config, _HF_CKPT_PATH).build(generator=object(), environment=client)

    assert captured["args"][2] is None  # message branch: no rollout_fn
    assert captured["config"] is config.environment
    environment_factory = captured["environment_factory"]
    first, second = environment_factory(), environment_factory()
    # Every sibling gets a fresh adapter over the one shared client.
    assert isinstance(first, ActorMessageEnv)
    assert isinstance(second, ActorMessageEnv)
    assert first is not second
    assert first._client is client  # noqa: SLF001
    assert second._client is client  # noqa: SLF001
    # The trusted environment.factory is NOT resolved in the rollout worker;
    # the rubric still resolves there as before.
    assert ("environment.factory", _MESSAGE_FACTORY_PATH) not in resolved
    assert ("rubric.fn", _REWARD_FN_PATH) in resolved


def test_rollout_factory_actor_mode_requires_the_environment_handle():
    config = _make_config(environment=_actor_environment())
    with pytest.raises(ValueError, match="environment"):
        RolloutServiceFactory(config, _HF_CKPT_PATH).build(generator=object())


def test_rollout_factory_inline_mode_rejects_an_environment_handle():
    for environment in (None, _message_environment()):
        config = _make_config(environment=environment)
        with pytest.raises(ValueError, match="environment"):
            RolloutServiceFactory(config, _HF_CKPT_PATH).build(
                generator=object(), environment=object()
            )


# ---------------------------------------------------------------------------
# RolloutServiceFactory composite rubric wiring (terms + group)
# ---------------------------------------------------------------------------

_COMPOSITE_TERM_PATH = "titaninfra.rl.gym.scoring:decimal_exact_reward"
_COMPOSITE_GROUP_PATH = "titaninfra.rl.gym.scoring:word_sorting_rank_reward"


def _composite_rubric(*, terms=True, group=True):
    from titaninfra.config import CompositeRubricConfig, GroupTermConfig, RewardTermConfig

    return CompositeRubricConfig(
        terms=(RewardTermConfig(fn=_COMPOSITE_TERM_PATH, weight=1.0),) if terms else (),
        group=GroupTermConfig(fn=_COMPOSITE_GROUP_PATH, weight=3.0) if group else None,
        normalize="weight_sum",
    )


def _capture_service_construction(monkeypatch, *, track_resolver=False):
    """Monkeypatch the service/renderer (and optionally the trusted resolver)."""
    from titaninfra.rl.runtime import monarch as runtime_module
    from titaninfra.rl.services import rollout as rollout_module

    captured: dict = {}
    resolved: list = []

    class _Service:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured.update(kwargs)

    monkeypatch.setattr(rollout_module, "RolloutService", _Service)
    monkeypatch.setattr(runtime_module, "_build_renderer", lambda *args, **kwargs: object())
    if track_resolver:

        def _tracking_resolve(path, *, what):
            resolved.append((what, path))
            return f"resolved:{path}"

        monkeypatch.setattr(runtime_module, "_resolve_trusted_path", _tracking_resolve)
    return captured, resolved


def test_rollout_factory_function_env_composite_rubric_wires_composed_pair(monkeypatch):
    from titaninfra.rl.rubrics.composed import ComposedRewardFn, GroupRewardFn

    captured, resolved = _capture_service_construction(monkeypatch, track_resolver=True)
    config = _make_config().model_copy(update={"rubric": _composite_rubric()})
    RolloutServiceFactory(config, _HF_CKPT_PATH).build(generator=object())

    reward_fn = captured["args"][3]
    assert isinstance(reward_fn, ComposedRewardFn)
    group_reward_fn = captured["group_reward_fn"]
    assert isinstance(group_reward_fn, GroupRewardFn)
    # Both wrappers carry the callables resolved from the configured paths.
    assert reward_fn._terms[0].fn == f"resolved:{_COMPOSITE_TERM_PATH}"  # noqa: SLF001
    assert reward_fn._terms[0].weight == 1.0  # noqa: SLF001
    assert group_reward_fn._group.fn == f"resolved:{_COMPOSITE_GROUP_PATH}"  # noqa: SLF001
    assert group_reward_fn._group.weight == 3.0  # noqa: SLF001
    assert group_reward_fn._term_weight_sum == 1.0  # noqa: SLF001
    # The legacy per-sibling path is never consulted for a composite rubric.
    assert ("rubric.fn", _REWARD_FN_PATH) not in resolved
    assert ("rubric.terms[0].fn", _COMPOSITE_TERM_PATH) in resolved
    assert ("rubric.group.fn", _COMPOSITE_GROUP_PATH) in resolved


def test_rollout_factory_message_env_composite_rubric_wires_the_same_pair(monkeypatch):
    from titaninfra.rl.rubrics.composed import ComposedRewardFn, GroupRewardFn

    captured, resolved = _capture_service_construction(monkeypatch, track_resolver=True)
    config = _make_config(environment=_message_environment()).model_copy(
        update={"rubric": _composite_rubric()}
    )
    RolloutServiceFactory(config, _HF_CKPT_PATH).build(generator=object())

    assert captured["args"][2] is None  # message branch: no rollout_fn
    assert captured["environment_factory"] == f"resolved:{_MESSAGE_FACTORY_PATH}"
    assert isinstance(captured["args"][3], ComposedRewardFn)
    assert isinstance(captured["group_reward_fn"], GroupRewardFn)
    assert ("environment.factory", _MESSAGE_FACTORY_PATH) in resolved
    assert ("environment.rollout_fn", _ROLLOUT_FN_PATH) not in resolved


def test_rollout_factory_legacy_rubric_keeps_resolution_and_passes_no_group_fn(monkeypatch):
    captured, resolved = _capture_service_construction(monkeypatch, track_resolver=True)
    config = _make_config()
    RolloutServiceFactory(config, _HF_CKPT_PATH).build(generator=object())

    # The legacy FunctionRubricConfig resolves exactly the existing reward_fn
    # and injects no group callable.
    assert captured["args"][3] == f"resolved:{_REWARD_FN_PATH}"
    assert captured["group_reward_fn"] is None
    assert ("rubric.fn", _REWARD_FN_PATH) in resolved


def test_rollout_factory_group_only_composite_passes_none_reward_fn(monkeypatch):
    from titaninfra.rl.rubrics.composed import GroupRewardFn

    captured, _ = _capture_service_construction(monkeypatch, track_resolver=True)
    config = _make_config().model_copy(update={"rubric": _composite_rubric(terms=False)})
    RolloutServiceFactory(config, _HF_CKPT_PATH).build(generator=object())

    assert captured["args"][3] is None
    group_reward_fn = captured["group_reward_fn"]
    assert isinstance(group_reward_fn, GroupRewardFn)
    assert group_reward_fn._term_weight_sum == 0.0  # noqa: SLF001


def test_rollout_factory_terms_only_composite_passes_no_group_fn(monkeypatch):
    from titaninfra.rl.rubrics.composed import ComposedRewardFn

    captured, _ = _capture_service_construction(monkeypatch, track_resolver=True)
    config = _make_config().model_copy(update={"rubric": _composite_rubric(group=False)})
    RolloutServiceFactory(config, _HF_CKPT_PATH).build(generator=object())

    assert isinstance(captured["args"][3], ComposedRewardFn)
    assert captured["group_reward_fn"] is None


def test_rollout_factory_composite_rubric_resolves_real_verifier_paths(monkeypatch):
    """Real ``_resolve_trusted_path``: a full composite config must build.

    Guards the seam against the legacy ``config.rubric.fn`` attribute access,
    which cannot resolve a ``CompositeRubricConfig`` (no ``fn`` attribute).
    """
    from titaninfra.rl.rubrics.composed import ComposedRewardFn, GroupRewardFn

    captured, _ = _capture_service_construction(monkeypatch)
    config = _make_config().model_copy(update={"rubric": _composite_rubric()})
    RolloutServiceFactory(config, _HF_CKPT_PATH).build(generator=object())

    assert isinstance(captured["args"][3], ComposedRewardFn)
    assert isinstance(captured["group_reward_fn"], GroupRewardFn)


def test_trainer_adapter_returns_all_rank_training_metrics():
    actor = _FakeActor([], "trainer", num_actors=2)

    class _Step:
        def __init__(self, version, metrics):
            self.policy_version = version
            self.metrics = metrics

    async def call(*args):
        assert args == (("groups",), 3)
        return _FakeValueMesh(
            [
                _Step(4, {
                    "loss/mean": 0.25,
                    "loss/ratio/max": 0.2,
                    "grad_norm": 1.0,
                    "prenormalized_metric_keys": ["loss/mean", "loss/ratio/max"],
                }),
                _Step(4, {
                    "loss/mean": 0.5,
                    "loss/ratio/max": 0.7,
                    "grad_norm": 2.0,
                    "prenormalized_metric_keys": ["loss/mean", "loss/ratio/max"],
                }),
            ]
        )

    actor.train_with_metrics = type("Endpoint", (), {"call": staticmethod(call)})()
    service = _TrainerServiceAdapter(actor, trainer_ranks=2)

    result = _run(service.train_with_metrics(("groups",), 3))

    assert result.policy_version == 4
    assert result.metrics["loss/mean"] == pytest.approx(0.75)
    assert result.metrics["loss/ratio/max"] == pytest.approx(0.7)
    assert result.metrics["grad_norm"] == [1.0, 2.0]
    assert [rank["grad_norm"] for rank in result.metrics["per_rank"]] == [1.0, 2.0]


def test_trainer_adapter_rejects_inconsistent_rank_versions():
    actor = _FakeActor([], "trainer", num_actors=2)

    class _Step:
        def __init__(self, version):
            self.policy_version = version
            self.metrics = {}

    async def call(*args):
        return _FakeValueMesh([_Step(4), _Step(5)])

    actor.train_with_metrics = type("Endpoint", (), {"call": staticmethod(call)})()

    with pytest.raises(RuntimeError, match="policy_version"):
        _run(_TrainerServiceAdapter(actor, trainer_ranks=2).train_with_metrics(("groups",), 3))


@pytest.mark.parametrize("ranks", [1, 3])
def test_trainer_adapter_rejects_wrong_rank_count_before_using_any_reply(ranks):
    actor = _FakeActor([], "trainer", num_actors=ranks, train_result=4, resume_state=_FRESH_RESUME_STATE)
    actor.train_with_metrics = _Endpoint(
        [], "train_with_metrics", returns=SimpleNamespace(policy_version=4, metrics={}), num_actors=ranks,
    )
    actor.save_checkpoint = _Endpoint([], "save_checkpoint", returns=True, num_actors=ranks)
    service = _TrainerServiceAdapter(actor, trainer_ranks=2)
    for method, args, kwargs in (
        ("initialize", (_make_config(),), {}),
        ("train", ((), 3), {}),
        ("train_with_metrics", ((), 3), {}),
        ("publish_weights", (4,), {}),
        ("save_checkpoint", ({"policy_version": 4},), {"optimizer_updated": True, "force": True}),
        ("resume_state", (), {}),
    ):
        with pytest.raises(RuntimeError, match=f"expected 2 rank results, got {ranks}"):
            _run(getattr(service, method)(*args, **kwargs))
        assert len(getattr(actor, method).calls) == 1


def test_trainer_adapter_rejects_rank_drift_before_forwarding_rank_zero():
    from dataclasses import replace
    from unittest.mock import AsyncMock

    actor = _FakeActor([], "trainer", num_actors=2)
    service = _TrainerServiceAdapter(actor, trainer_ranks=2)
    actor.train.call = AsyncMock(return_value=_FakeValueMesh([4, 5]))
    with pytest.raises(RuntimeError, match="policy_version"):
        _run(service.train((), 3))
    actor.resume_state.call = AsyncMock(return_value=_FakeValueMesh([
        _FRESH_RESUME_STATE, {**_FRESH_RESUME_STATE, "data_cursor": 8},
    ]))
    with pytest.raises(RuntimeError, match="resume_state"):
        _run(service.resume_state())
    first, second = _publish_receipt(1), _publish_receipt(1, 1)
    for receipts in (
        [first, first], [second, first], [first, _publish_receipt(1, 2)], [first, _publish_receipt(2, 1)],
        [first, replace(second, weight_version="2")], [first, replace(second, policy_version=True)],
        [first, replace(second, sender_rank=True)], [_publish_receipt(2), _publish_receipt(2, 1)],
        [first, replace(second, num_generators=2)], [first, replace(second, num_generators=True)],
        [replace(first, num_generators=0), replace(second, num_generators=0)],
    ):
        actor.publish_weights.call = AsyncMock(return_value=_FakeValueMesh(receipts))
        with pytest.raises(RuntimeError, match="publish_weights"):
            _run(service.publish_weights(1))
    actor.publish_weights.call = AsyncMock(return_value=_FakeValueMesh([first, second]))
    assert _run(service.publish_weights(1)) is first


def test_trainer_adapter_release_unused_memory_fans_out_and_returns_rank0_mapping():
    """The co-located schedule releases the trainer's unused allocator cache on
    every rank between the train phase and the vLLM wake: the adapter awaits
    the full fan-out (Monarch ``.call`` resolves only once every rank answered)
    and unwraps rank 0's mapping verbatim, like ``resume_state``."""
    actor = _FakeActor([], "trainer", num_actors=2)
    rank0_stats = {
        "allocated_before": 70,
        "reserved_before": 74,
        "allocated_after": 70,
        "reserved_after": 60,
        "released_reserved": 14,
    }
    rank1_stats = {
        "allocated_before": 69,
        "reserved_before": 73,
        "allocated_after": 69,
        "reserved_after": 58,
        "released_reserved": 15,
    }
    fanouts: list[str] = []

    async def call():
        fanouts.append("all-ranks")
        return _FakeValueMesh([rank0_stats, rank1_stats])

    actor.release_unused_memory = type("Endpoint", (), {"call": staticmethod(call)})()
    service = _TrainerServiceAdapter(actor, trainer_ranks=2)

    result = _run(service.release_unused_memory())

    assert result is rank0_stats  # rank 0's mapping, verbatim
    assert fanouts == ["all-ranks"]  # one fan-out awaited to completion


def test_initial_state_exposes_the_rank0_resume_record():
    config = _make_config()
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)
    # Read after trainer initialize, unwrapped from the trainer mesh's
    # ValueMesh: a plain dict, never the mesh container.
    assert runtime.initial_state == _FRESH_RESUME_STATE
    assert isinstance(runtime.initial_state, dict)
    assert runtime.trainer_performance is None
    assert seams.trainer_actor.resume_state.calls == [((), {})]


def _performance_receipt(config, mode="off"):
    from titaninfra.monitoring.experiment import performance_hparams

    bound = SimpleNamespace(
        training=SimpleNamespace(
            disable_accelerator_graphs=mode == "off",
            accelerator_graph_per_microbatch_group=mode == "per_group",
            preprocess_microbatch_groups_lazily=False,
        ),
        parallelism=config.model.to_torchtitan_parallelism_config(),
        precision=SimpleNamespace(dtype="float32", param_dtype="bfloat16", reduce_dtype="float32"),
    )
    return performance_hparams(config.model, config.train, rl=config, trainer_config=bound)


def test_rl_archive_requires_agreed_model_execution_without_exporting_the_digest():
    import hashlib
    import json
    from unittest.mock import AsyncMock, Mock

    from titaninfra.rl.metrics_export import RLMetricsExporter

    model = make_test_model_config(name="qwen2_5/debugmodel", attn_backend="varlen")
    config = _make_config().model_copy(update={"model": model})
    fields = config.model_dump(mode="json")
    original = json.dumps(fields, sort_keys=True)
    with pytest.raises(ValueError, match="attn_backend"):
        RLConfig.from_manifest(fields)
    digest = hashlib.sha256(json.dumps(fields["model"], sort_keys=True).encode()).hexdigest()
    expected = {"attn_backend": "varlen", "model_sha256": digest}
    missing = _performance_receipt(config)
    receipt = {**missing, "model_execution": expected}
    stale = {**expected, "attn_backend": "flex"}
    actor = _FakeActor([], "trainer", num_actors=2)
    adapter = _TrainerServiceAdapter(actor, trainer_ranks=2)
    for other in (missing, {**missing, "model_execution": stale}):
        actor.initialize.call = AsyncMock(return_value=_FakeValueMesh([receipt, other]))
        with pytest.raises(RuntimeError, match="invalid or missing performance"):
            _run(adapter.initialize(config))
    actor.initialize.call = AsyncMock(return_value=_FakeValueMesh([receipt, receipt]))
    agreed = _run(adapter.initialize(config))
    logger = Mock()
    exporter = RLMetricsExporter(sink=None, loggers=[logger], task="rl", run_id="run", attempt=1)
    output = SimpleNamespace(state={"model_execution": stale})
    with pytest.raises(ValueError, match="Conflicting model_execution"):
        exporter.bind_trainer_performance(config, output, agreed)
    assert output.state == {"model_execution": stale}
    logger.bind_trainer_performance.assert_not_called()
    output.state = {}
    exporter.bind_trainer_performance(config, output, agreed)
    assert agreed == receipt
    logger.bind_trainer_performance.assert_called_once_with(missing)
    assert output.state["trainer_performance"] == missing
    restored = RLConfig.from_manifest(fields, model_execution=output.state["model_execution"])
    assert restored.model_dump(mode="json") == fields
    assert json.dumps(fields, sort_keys=True) == original


def test_startup_exposes_only_agreed_performance_outside_resume_state():
    config = _make_config()
    seams = _make_seams(config)
    receipt = _performance_receipt(config)
    seams.trainer_actor.initialize._returns = receipt
    runtime = _make_runtime(config, seams)
    try:
        assert runtime.trainer_performance == receipt
        assert runtime.trainer_performance["resolved"] is not receipt["resolved"]
        assert seams.trainer_actor.initialize.calls == [((), {})]
        assert seams.trainer_actor.resume_state.calls == [((), {})]
        assert runtime.initial_state == seams.captured["initial_state"] == _FRESH_RESUME_STATE
    finally:
        runtime.close()


@pytest.mark.parametrize("other", ["missing", "different"])
def test_startup_rejects_partial_or_divergent_auto_receipts_before_generator_start(other):
    from unittest.mock import AsyncMock

    from titaninfra.monitoring.experiment import validate_trainer_performance

    # The text-only flavor can capture all four candidates in one group.
    # Kimi-VL has a vision encoder, so its first receipt would already be invalid.
    config = _make_config(trainer_gpus=4).model_copy(update={"model": {"name": "kimi_k2_7/moonlight-16B-A3B"}})
    seams = _make_seams(config, device_ids=("0", "1", "2", "3", "4"))
    first = _performance_receipt(config, "all_groups")
    last = None if other == "missing" else _performance_receipt(config, "off")
    assert validate_trainer_performance(config, first) == first
    if last is not None:
        assert validate_trainer_performance(config, last) == last
    seams.trainer_actor.initialize.call = AsyncMock(return_value=_FakeValueMesh([first, first, first, last]))
    message = "missing performance" if last is None else "inconsistent performance"
    with pytest.raises(RuntimeError, match=message):
        _make_runtime(config, seams)
    seams.trainer_actor.initialize.call.assert_awaited_once_with()
    assert seams.trainer_actor.resume_state.calls == []
    assert seams.generator_actor.start.calls == []
    assert seams.trainer_actor.close.calls == [((), {})]


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("requested", "local_compile_regions", ["PRIVATE"]),
        ("requested", "accelerator_graph", "off"),
        ("resolved", "num_pp_microbatches", True),
        ("resolved", "disable_accelerator_graphs", 1),
        ("resolved", "compute_dtype", "float32"),
        ("resolved", "fsdp_symm_mem_scope", "PRIVATE"),
        ("resolved", "preprocess_microbatch_groups_lazily", True),
    ],
)
def test_unanimous_invalid_trainer_performance_is_rejected_without_echoing_worker_values(section, key, value):
    config = _make_config()
    receipt = _performance_receipt(config)
    receipt[section][key] = value
    actor = _FakeActor([], "trainer", num_actors=2)
    actor.initialize._returns = receipt
    with pytest.raises(RuntimeError, match="invalid or missing performance") as exc:
        _run(_TrainerServiceAdapter(actor, trainer_ranks=2).initialize(config))
    assert "PRIVATE" not in str(exc.value) + str(exc.value.__cause__)


def test_fresh_run_skips_the_resume_weight_transaction():
    config = _make_config()
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)
    # Fresh (policy_version=0) goes straight to the controller: no quiesce,
    # no publish, no restore.
    assert seams.generator_actor.pause.calls == []
    assert seams.trainer_actor.publish_weights.calls == []
    assert seams.generator_actor.restore.calls == []
    assert seams.trainer_actor.train.calls == []
    assert seams.captured["initial_state"] == _FRESH_RESUME_STATE
    runtime.close()


def _startup_cache_release_case(enabled, resume_state=None, *, error=None):
    data = _make_config(resources=ColocatedGPUConfig(gpus=2)).model_dump()
    if enabled is not None:
        data["resources"]["release_trainer_cache_before_generator_start"] = enabled
    config = RLConfig.model_validate(data)
    seams = _make_seams(config, device_ids=("0", "1"), resume_state=resume_state)
    seams.trainer_actor.release_unused_memory = _Endpoint(
        seams.events,
        "trainer.release_unused_memory",
        returns={"released_reserved": 0},
        error=error,
        num_actors=config.resources.trainer_gpus,
    )
    return config, seams


@pytest.mark.parametrize("resume_state", [_FRESH_RESUME_STATE, _RESUME_STATE_N3])
def test_colocated_startup_releases_cache_after_version_read_and_before_all_generators(resume_state):
    config, seams = _startup_cache_release_case(True, resume_state)
    runtime = _make_runtime(config, seams)
    release = seams.events.index("trainer.release_unused_memory")
    assert seams.events.index("trainer.initialize") < seams.events.index("trainer.resume_state") < release
    for index, actor in enumerate(seams.generator_actors):
        assert release < seams.events.index(f"generator_{index}.start")
        assert actor.start.calls == [((), {})]
    assert seams.trainer_actor.release_unused_memory.calls == [((), {})]
    assert runtime.initial_state == resume_state
    assert seams.trainer_actor.train.calls == []
    if resume_state["policy_version"]:
        publish = seams.events.index("trainer.publish_weights")
        assert all(seams.events.index(f"generator_{i}.start") < publish for i in range(2))
        assert seams.trainer_actor.publish_weights.calls == [((3,), {})]
        expected = _publish_receipt(3, num_generators=2)
        assert all(actor.restore.calls == [((3, expected), {})] for actor in seams.generator_actors)
    else:
        assert seams.trainer_actor.publish_weights.calls == []
    runtime.close()


@pytest.mark.parametrize("enabled", [None, False])
def test_colocated_startup_skips_cache_release_when_disabled(enabled):
    config, seams = _startup_cache_release_case(enabled)
    runtime = _make_runtime(config, seams)
    assert not config.resources.release_trainer_cache_before_generator_start
    assert "release_trainer_cache_before_generator_start" not in config.resources.model_dump()
    assert seams.trainer_actor.release_unused_memory.calls == []
    assert all(actor.start.calls == [((), {})] for actor in seams.generator_actors)
    runtime.close()


def test_startup_cache_release_failure_stops_provisioning_before_any_generator_starts():
    config, seams = _startup_cache_release_case(True, error=RuntimeError("cache release failed"))
    with pytest.raises(RuntimeError, match="cache release failed"):
        _make_runtime(config, seams)
    assert seams.trainer_actor.release_unused_memory.calls == [((), {})]
    assert all(actor.start.calls == [] and actor.close.calls == [((), {})] for actor in seams.generator_actors)


def test_startup_cache_release_cannot_run_before_resume_version_validation():
    config, seams = _startup_cache_release_case(True, {**_FRESH_RESUME_STATE, "policy_version": True})
    with pytest.raises(ValueError, match="resume policy_version"):
        _make_runtime(config, seams)
    assert seams.trainer_actor.release_unused_memory.calls == []
    assert all(actor.start.calls == [] for actor in seams.generator_actors)


@pytest.mark.parametrize("gap,error", [(True, ValueError), (13, ValueError), (9, RuntimeError)])
def test_invalid_empty_resume_precedes_pool_start_and_publication(gap, error):
    state = dict(_RESUME_STATE_N3, step_serial=12, consecutive_empty=gap)
    config, seams = _startup_cache_release_case(True, state)
    with pytest.raises(error, match="consecutive_empty"):
        _make_runtime(config, seams)
    assert seams.trainer_actor.publish_weights.calls == []
    assert seams.trainer_actor.release_unused_memory.calls == []
    assert all(actor.start.calls == [] for actor in seams.generator_actors)


def test_resume_replays_weights_without_training_and_passes_initial_state():
    config = _make_config()
    evidence = _verification(3, restore=True)
    seams = _make_seams(
        config,
        resume_state=_RESUME_STATE_N3,
        restore_result=evidence,
        controller_result=_committed_result(4),
    )
    runtime = _make_runtime(config, seams)

    # Construction order: initialize -> read the resume record -> generator
    # up -> quiesce -> publish N -> restore -> controller.
    assert seams.events == [
        ("cpu", 1),
        ("gpu", ("1", "2", "3")),
        "elastic:trainer",
        "elastic:generator",
        "spawn:trainer",
        "spawn:generator",
        "spawn:rollout_worker",
        "trainer.initialize",
        "trainer.resume_state",
        "generator.start",
        "generator.pause",
        "trainer.publish_weights",
        "generator.restore",
        "controller",
    ]

    # The resume transaction: pause exactly like the controller's weight
    # swap, publish the committed version N, restore with the receipt.
    assert seams.generator_actor.pause.calls == [(("wait",), {"clear_cache": True})]
    assert seams.trainer_actor.publish_weights.calls == [((3,), {})]
    assert seams.generator_actor.restore.calls == [((3, _publish_receipt(3)), {})]
    assert seams.generator_actor.restore.results == [evidence]

    # No optimizer step and no N-1 replay: the run resumes at N directly.
    assert seams.trainer_actor.train.calls == []

    # The same record the runtime read off rank 0 is handed to the controller
    # factory as a keyword.
    assert runtime.initial_state == _RESUME_STATE_N3
    assert seams.captured["initial_state"] == _RESUME_STATE_N3


def test_two_generator_resume_publishes_and_restores_every_replica():
    config = _make_config(generator_gpus=2)
    evidence = WeightVerification(
        policy_version=3,
        previous_policy_version=0,
        weight_version="3",
        checksum_count=4,
        changed=2,
        unchanged=2,
        changed_keys=("weight.a", "weight.b"),
        added=(),
        removed=(),
    )
    seams = _make_seams(
        config,
        device_ids=("0", "1", "2", "3"),
        resume_state=_RESUME_STATE_N3,
        restore_result=evidence,
    )
    _make_runtime(config, seams)

    assert len(seams.trainer_actor.publish_weights.calls) == 1
    for actor in seams.generator_actors:
        assert actor.start.calls == [((), {})]
        assert actor.pause.calls == [(("wait",), {"clear_cache": True})]
        assert actor.restore.calls == [((3, _publish_receipt(3, num_generators=2)), {})]
        assert actor.verify_and_resume.calls == []


def test_second_generator_start_failure_closes_every_actor_before_mesh_stop():
    config = _make_config(generator_gpus=2)
    seams = _make_seams(config, device_ids=("0", "1", "2", "3"))
    failure = RuntimeError("second replica born evidence failed")
    seams.generator_actors[1].start._error = failure

    with pytest.raises(RuntimeError, match="born evidence"):
        _make_runtime(config, seams)

    for actor in (seams.rollout_actor, *seams.generator_actors, seams.trainer_actor):
        assert len(actor.close.calls) == 1
    for mesh in (seams.rollout_mesh, *seams.generator_meshes, seams.trainer_mesh):
        assert mesh.stop_calls == 1


def test_resume_runtime_runs_steps_and_closes_normally():
    config = _make_config()
    seams = _make_seams(
        config,
        resume_state=_RESUME_STATE_N3,
        controller_result=_committed_result(4),
    )
    runtime = _make_runtime(config, seams)
    result = runtime.run_step(("s-1", "s-2"))
    assert result is not None
    baseline = len(seams.events)
    runtime.close()
    runtime.close()
    assert seams.events[baseline:] == _expected_teardown_events()


def test_spawn_parameters_come_from_resources_and_device_plan():
    config = _make_config(trainer_gpus=2, generator_gpus=1, rollout_workers=1)
    seams = _make_seams(config, device_ids=["1", "2", "3"])
    _make_runtime(config, seams)
    # CPU rollout mesh sized from resources.rollout_workers.
    assert seams.cpu_calls == [1]
    # GPU meshes planned from the explicit device list: GPU 0 skipped, so the
    # provisioner hands "1,2" to the trainer and "3" to the generator.
    assert seams.gpu_calls == [["1", "2", "3"]]
    # Torch-elastic rendezvous runs on the GPU meshes (trainer before generator).
    assert seams.elastic_calls == [seams.trainer_mesh, seams.generator_mesh]


def test_two_generators_use_all_four_devices_with_distinct_clients_and_global_teardown():
    config = _make_config(generator_gpus=2, max_concurrent_rollouts=16)
    seams = _make_seams(config, device_ids=("0", "1", "2", "3"))
    runtime = _make_runtime(config, seams)

    assert seams.gpu_calls == [["0", "1", "2", "3"]]
    assert seams.elastic_calls == [
        seams.trainer_mesh,
        seams.generator_meshes[0],
        seams.generator_meshes[1],
    ]
    for index, mesh in enumerate(seams.generator_meshes):
        name, actor_cls, args, _ = mesh.spawns[0]
        assert name == f"generator_{index}"
        assert actor_cls is GeneratorActor
        factory = args[0]
        assert factory.model_family == "kimi_k2_7"
        assert factory.renderer_family == "kimi_vl"
        expected_port = 18090 + index
        assert factory.server_port == expected_port
        assert factory.vllm_config.base_url == f"http://127.0.0.1:{expected_port}"
        command = factory.server_command
        assert command[command.index("--max-num-seqs") + 1] == "8"

    _, _, _, rollout_kwargs = seams.rollout_mesh.spawns[0]
    assert rollout_kwargs["generator"] == seams.generator_actors
    assert seams.captured["generator"].num_generators == 2

    runtime.close()
    for actor in seams.generator_actors:
        assert len(actor.start.calls) == 1
        assert len(actor.close.calls) == 1
    for mesh in (seams.rollout_mesh, *seams.generator_meshes, seams.trainer_mesh):
        assert mesh.stop_calls == 1


def test_colocated_four_generators_share_four_devices_with_two_resident_trainer_ranks():
    config = _make_config(
        resources=ColocatedGPUConfig(gpus=4, trainer_gpus=2, max_concurrent_rollouts=32),
    )
    seams = _make_seams(config, device_ids=("0", "1", "2", "3"))
    runtime = _make_runtime(config, seams)

    assert config.resources.trainer_gpus == 2
    assert seams.gpu_calls == [["0", "1", "2", "3"]]
    assert seams.captured["generator"].num_generators == 4
    assert seams.captured["schedule"] is ScheduleMode.COLOCATED_SLEEP
    assert len(seams.generator_meshes) == 4
    for index, mesh in enumerate(seams.generator_meshes):
        factory = mesh.spawns[0][2][0]
        command = factory.server_command
        assert "--enable-sleep-mode" in command
        expected_utilization = "0.4" if index < 2 else "0.85"
        assert factory.vllm_config.gpu_memory_utilization == float(expected_utilization)
        assert factory.vllm_config.enable_sleep_mode is True
        assert factory.vllm_config.sleep_level == 1
        assert factory.vllm_config.max_num_seqs == 8
        assert command[command.index("--gpu-memory-utilization") + 1] == expected_utilization
        assert command[command.index("--max-num-seqs") + 1] == "8"
        # Co-located runs set the NCCL multi-rank switch on every replica.
        assert dict(factory.server_env)["NCCL_MULTI_RANK_GPU_ENABLE"] == "1"

    runtime.close()


def test_colocated_four_generators_share_four_devices_with_four_resident_trainer_ranks():
    """Real 4+4 same-card recipe: four trainer ranks, four sleeping replicas.

    The device plan stays exactly the four shared cards, the trainer mesh
    fans out to four ranks, and every replica shares a trainer card so all
    four use the co-located memory target (never the exclusive 0.85).
    """
    config = _make_config(
        resources=ColocatedGPUConfig(gpus=4, max_concurrent_rollouts=32),
    )
    seams = _make_seams(config, device_ids=("0", "1", "2", "3"))
    runtime = _make_runtime(config, seams)

    # The plan is exactly the four shared cards — no extra device is reserved
    # for a disjoint role split.
    assert seams.gpu_calls == [["0", "1", "2", "3"]]
    # The trainer mesh is a four-rank fan-out (one ValueMesh slot per rank).
    assert config.resources.trainer_gpus == 4
    assert seams.trainer_actor.train._num_actors == 4
    assert seams.captured["generator"].num_generators == 4
    assert seams.captured["schedule"] is ScheduleMode.COLOCATED_SLEEP
    assert len(seams.generator_meshes) == 4
    for index, mesh in enumerate(seams.generator_meshes):
        factory = mesh.spawns[0][2][0]
        command = factory.server_command
        assert "--enable-sleep-mode" in command
        # All four replicas share a trainer card: the co-located memory
        # target applies to every index, unlike the two-rank mixed topology.
        assert command[command.index("--gpu-memory-utilization") + 1] == "0.4"
        assert command[command.index("--max-num-seqs") + 1] == "8"
        # The co-located server env carries the experimental NCCL multi-rank
        # switch on every shared card (VLLM_SERVER_DEV_MODE stays set).
        server_env = dict(factory.server_env)
        assert server_env["VLLM_SERVER_DEV_MODE"] == "1"
        assert server_env["NCCL_MULTI_RANK_GPU_ENABLE"] == "1"

    runtime.close()
    for actor in seams.generator_actors:
        assert actor.start.calls == [((), {})]
        assert len(actor.close.calls) == 1
    assert seams.trainer_actor.close.calls


def test_static_generator_launch_keeps_native_sleep_disabled():
    config = _make_config()
    command, _, env = _default_generator_server_spec(config, _HF_CKPT_PATH)

    assert "--enable-sleep-mode" not in command
    assert "--async-scheduling" not in command
    assert "--no-async-scheduling" in command
    assert "--max-num-batched-tokens" not in command
    assert command[command.index("--gpu-memory-utilization") + 1] == "0.85"
    assert command[command.index("--max-num-seqs") + 1] == "8"
    # Static disjoint roles never opt into NCCL multi-rank sharing.
    assert dict(env) == {"VLLM_SERVER_DEV_MODE": "1"}


def test_colocated_generator_server_spec_carries_nccl_multi_rank_switch():
    """Co-located server env is self-consistent for the shared-card NCCL pair.

    The first weight publish builds a communicator between the trainer rank
    and the vLLM server on the same card; both sides need the experimental
    NCCL switch or NCCL 2.30+ refuses the multi-rank-per-GPU topology. The
    server subprocess inherits the generator proc's bootstrap env too — this
    makes the launch contract explicit rather than inherited-by-accident.
    """
    config = _make_config(
        resources=ColocatedGPUConfig(gpus=4),
    )
    for index in range(config.resources.generator_gpus):
        _, _, env = _default_generator_server_spec(config, _HF_CKPT_PATH, index)
        env_map = dict(env)
        assert env_map["VLLM_SERVER_DEV_MODE"] == "1"
        assert env_map["NCCL_MULTI_RANK_GPU_ENABLE"] == "1"


@pytest.mark.parametrize("enabled", [None, True, False])
def test_flashinfer_autotune_preserves_engine_default_and_replica_settings(enabled):
    original = _make_config()
    raw = original.generator.model_dump()
    assert "enable_flashinfer_autotune" not in raw
    generator = RLGeneratorConfig(**raw, enable_flashinfer_autotune=enabled)
    config = _make_config(generator=generator)
    assert config.generator_for_replica().enable_flashinfer_autotune is enabled
    if enabled is None:
        assert config.model_dump(mode="json") == original.model_dump(mode="json")
    else:
        assert config.model_dump(mode="json")["generator"]["enable_flashinfer_autotune"] is enabled
    command, _, _ = _default_generator_server_spec(config, _HF_CKPT_PATH)
    flags = [arg for arg in command if arg.endswith("-flashinfer-autotune")]
    expected = {None: [], True: ["--enable-flashinfer-autotune"], False: ["--disable-flashinfer-autotune"]}
    assert flags == expected[enabled]


@pytest.mark.parametrize("invalid", [0, 1, "false", "true"])
def test_flashinfer_autotune_requires_a_strict_boolean(invalid):
    with pytest.raises(ValueError, match="enable_flashinfer_autotune"):
        RLGeneratorConfig(**_make_config().generator.model_dump(), enable_flashinfer_autotune=invalid)


def test_vllm_tuning_config_reaches_the_real_server_launcher():
    generator = RLGeneratorConfig(
        base_url="http://127.0.0.1:18090",
        stop_token_ids=(163586,),
        policy_version=0,
        expected_weight_version="default",
        seed=42,
        max_num_seqs=32,
        max_num_batched_tokens=16384,
        enforce_eager=False,
        async_scheduling=True,
        enable_prefix_caching=True,
    )
    config = _make_config(generator=generator)

    command, _, _ = _default_generator_server_spec(config, _HF_CKPT_PATH)

    assert "--enforce-eager" not in command
    assert "--disable-prefix-caching" not in command
    assert "--enable-prefix-caching" in command
    assert "--async-scheduling" in command
    assert command[command.index("--max-num-seqs") + 1] == "32"
    assert command[command.index("--max-num-batched-tokens") + 1] == "16384"


def test_generator_launch_can_offload_cuda_graph_memory_for_sleep():
    generator = RLGeneratorConfig(
        base_url="http://127.0.0.1:18090",
        enforce_eager=False,
        seed=42,
        expected_weight_version="default",
    )
    config = _make_config(
        generator=generator, resources=ColocatedGPUConfig(gpus=2, sleep_mode_offload_cudagraph=True)
    )

    command, _, _ = _default_generator_server_spec(config, _HF_CKPT_PATH)

    assert "--enable-sleep-mode" in command
    assert "--sleep-mode-offload-cudagraph" in command


def test_role_device_plan_reuses_cards_only_for_colocated_generators():
    from titaninfra.rl.runtime.monarch import plan_role_device_ids

    ids = ["0", "1", "2", "3"]
    disjoint = DisjointGPUConfig(trainer_gpus=2, generator_gpus=2)
    shared = ColocatedGPUConfig(gpus=4, trainer_gpus=2)
    assert plan_role_device_ids(ids, disjoint) == (ids[:2], ids[2:])
    assert plan_role_device_ids(ids, shared) == (ids[:2], ids)
    for invalid in (ids[:-1], [*ids, "4"], ["1", "1", "2", "3"]):
        with pytest.raises(ValueError, match="unique device IDs"):
            plan_role_device_ids(invalid, shared)


def test_merge_role_bootstrap_env_sets_nccl_switch_only_when_colocated():
    """The experimental NCCL multi-rank switch is co-located-only.

    NCCL 2.30+ aborts a communicator whose ranks share a GPU unless
    ``NCCL_MULTI_RANK_GPU_ENABLE=1``. The co-located schedule puts one
    trainer rank and one vLLM server on the same card, so both GPU roles get
    the switch; static disjoint roles must keep the provisioned mask alone.
    """
    from titaninfra.rl.runtime.monarch import _merge_role_bootstrap_env

    mask = {"CUDA_VISIBLE_DEVICES": "0,1"}
    merged = _merge_role_bootstrap_env(mask, is_colocated=True)
    assert merged == {
        "CUDA_VISIBLE_DEVICES": "0,1",
        "NCCL_MULTI_RANK_GPU_ENABLE": "1",
    }
    # The input mask is copied, never mutated.
    assert mask == {"CUDA_VISIBLE_DEVICES": "0,1"}

    static = _merge_role_bootstrap_env(mask, is_colocated=False)
    assert static == {"CUDA_VISIBLE_DEVICES": "0,1"}
    assert "NCCL_MULTI_RANK_GPU_ENABLE" not in static


def test_merge_role_bootstrap_env_keeps_existing_mask_entries():
    from titaninfra.rl.runtime.monarch import _merge_role_bootstrap_env

    merged = _merge_role_bootstrap_env(
        {"CUDA_VISIBLE_DEVICES": "2", "OTHER": "x"}, is_colocated=True
    )
    assert merged == {
        "CUDA_VISIBLE_DEVICES": "2",
        "OTHER": "x",
        "NCCL_MULTI_RANK_GPU_ENABLE": "1",
    }


def test_device_ids_none_plans_zero_based_range():
    config = _make_config(trainer_gpus=2, generator_gpus=1, rollout_workers=1)
    seams = _make_seams(config, device_ids=None)
    _make_runtime(config, seams)
    assert seams.gpu_calls == [["0", "1", "2"]]


def test_config_resources_device_ids_feed_the_plan_when_seam_unset():
    config = _make_config(trainer_gpus=2, generator_gpus=1, rollout_workers=1)
    config = config.model_copy(
        update={"resources": config.resources.model_copy(update={"device_ids": ("1", "2", "3")})}
    )
    seams = _make_seams(config, device_ids=None)
    _make_runtime(config, seams)
    assert seams.gpu_calls == [["1", "2", "3"]]


def test_device_ids_seam_cannot_override_config_resources():
    config = _make_config(trainer_gpus=2, generator_gpus=1, rollout_workers=1)
    config = config.model_copy(
        update={"resources": config.resources.model_copy(update={"device_ids": ("4", "5", "6")})}
    )
    seams = _make_seams(config, device_ids=["1", "2", "3"])
    with pytest.raises(ValueError, match="agree with resources.device_ids"):
        _make_runtime(config, seams)
    assert seams.events == []


def test_actors_spawn_on_their_meshes_with_picklable_args():
    config = _make_config()
    seams = _make_seams(config)
    _make_runtime(config, seams)

    assert [name for name, _, _, _ in seams.rollout_mesh.spawns] == ["rollout_worker"]
    assert seams.rollout_mesh.spawns[0][1] is RolloutWorkerActor

    assert [name for name, _, _, _ in seams.trainer_mesh.spawns] == ["trainer"]
    assert seams.trainer_mesh.spawns[0][1] is TrainerActor

    assert [name for name, _, _, _ in seams.generator_mesh.spawns] == ["generator"]
    assert seams.generator_mesh.spawns[0][1] is GeneratorActor

    # The rollout actor reaches the generator over the actor boundary: the
    # generator handle is a spawn keyword, which real Monarch ships
    # out-of-band as a remote reference (upstream passes generator handles
    # to the router actor the same way). It is identity-checked here, not
    # stdlib-pickled; the config/factory payload in every positional arg
    # must stdlib-pickle now — never "cloudpickle might rescue it later".
    _, _, _, rollout_kwargs = seams.rollout_mesh.spawns[0]
    assert rollout_kwargs["generator"] is seams.generator_actor
    actor_handles = {
        id(seams.rollout_actor),
        id(seams.trainer_actor),
        id(seams.generator_actor),
    }
    for mesh in (seams.rollout_mesh, seams.trainer_mesh, seams.generator_mesh):
        for _, _, args, kwargs in mesh.spawns:
            for value in args:
                assert pickle.loads(pickle.dumps(value)) == value
            for value in kwargs.values():
                if id(value) in actor_handles:
                    continue
                assert pickle.loads(pickle.dumps(value)) == value


def test_trainer_actor_receives_picklable_service_factory():
    config = _make_config()
    seams = _make_seams(config)
    _make_runtime(config, seams)
    _, _, args, _ = seams.trainer_mesh.spawns[0]
    (factory,) = args
    clone = pickle.loads(pickle.dumps(factory))
    assert clone == factory
    assert clone is not factory
    assert clone.config is not None
    assert clone.hf_ckpt_path == _HF_CKPT_PATH


def test_controller_factory_receives_adapted_services_and_algorithm():
    config = _make_config()
    seams = _make_seams(config)
    _make_runtime(config, seams)
    assert seams.captured["algorithm"] is config.algorithm
    for key in ("rollout", "trainer", "generator"):
        assert seams.captured[key] is not None
        assert seams.captured[key] is not seams.rollout_actor


# ---------------------------------------------------------------------------
# Synchronous bridge: run_step drives the internal event loop
# ---------------------------------------------------------------------------


def test_run_step_returns_controller_result_verbatim():
    config = _make_config()
    result = _committed_result(3)
    seams = _make_seams(config, controller_result=result)
    runtime = _make_runtime(config, seams)
    samples = ("sample-a", "sample-b")
    assert runtime.run_step(samples) is result
    assert seams.controller.run_step_calls == [samples]


def test_rollout_test_uses_freeze_step_without_training_or_weight_publish():
    config = _make_config()
    result = _committed_result(0)
    result = dataclasses.replace(result, optimizer_updated=False)
    seams = _make_seams(config, controller_result=result)
    runtime = _make_runtime(config, seams)
    samples = ("sample-a", "sample-b")

    assert runtime.run_rollout_test(samples) is result
    assert seams.controller.freeze_step_calls == [samples]
    assert seams.controller.run_step_calls == []
    assert seams.trainer_actor.train.calls == []
    assert seams.trainer_actor.publish_weights.calls == []


def _seams_with_recording_controller(config, *, controller_result):
    """Seams whose controller records the ``include_groups`` bridge kwarg."""
    captured: dict = {}

    def controller_factory(rollout_service, trainer_service, generator_service, algorithm, *, initial_state=None):
        controller = _KwargsRecordingController(captured["events"], result=controller_result)
        captured["controller"] = controller
        return controller

    events: list = []
    captured["events"] = events
    seams = _make_seams(config, controller_factory_override=controller_factory)
    return seams, captured


def test_run_step_record_rollouts_true_bridges_include_groups_to_controller():
    config = _make_config().model_copy(
        update={"train": {"logging": {"rl": RLDiagnosticsConfig(record_rollouts=True)}}}
    )
    result = _committed_result(2)
    seams, captured = _seams_with_recording_controller(config, controller_result=result)
    runtime = _make_runtime(config, seams)
    samples = ("sample-a", "sample-b")

    assert runtime.run_step(samples) is result
    assert captured["controller"].run_step_calls == [samples]
    assert captured["controller"].run_step_include_groups == [True]


def test_run_step_record_rollouts_false_keeps_legacy_controller_call_shape():
    # The default recipe keeps the legacy call shape: the fake controller has
    # no ``include_groups`` parameter at all, so any kwarg would raise.
    config = _make_config()
    assert config.train.logging.rl.record_rollouts is False
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)
    samples = ("sample-a", "sample-b")

    assert runtime.run_step(samples) is not None
    assert seams.controller.run_step_calls == [samples]


def test_rollout_test_bridges_include_groups_to_freeze_step_only_when_requested():
    config = _make_config()
    result = dataclasses.replace(_committed_result(0), optimizer_updated=False)
    seams, captured = _seams_with_recording_controller(config, controller_result=result)
    runtime = _make_runtime(config, seams)
    samples = ("sample-a", "sample-b")

    assert runtime.run_rollout_test(samples) is result
    assert captured["controller"].freeze_step_include_groups == [False]
    assert captured["controller"].run_step_calls == []

    assert runtime.run_rollout_test(samples, include_groups=True) is result
    assert captured["controller"].freeze_step_include_groups == [False, True]
    assert captured["controller"].freeze_step_calls == [samples, samples]
    assert captured["controller"].run_step_calls == []


def test_run_step_uses_one_private_loop_on_a_dedicated_thread():
    config = _make_config()
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)
    main_thread = threading.get_ident()
    runtime.run_step(("s1", "s2"))
    runtime.run_step(("s3", "s4"))
    loops = seams.controller.observed_loops
    threads = seams.controller.observed_threads
    assert len(loops) == 2 and loops[0] is loops[1]
    assert len(set(threads)) == 1 and threads[0] != main_thread


def test_run_step_propagates_controller_exception_unchanged():
    config = _make_config()
    boom = RuntimeError("nccl rendezvous timeout")
    seams = _make_seams(config, controller_error=boom)
    runtime = _make_runtime(config, seams)
    with pytest.raises(RuntimeError) as excinfo:
        runtime.run_step(("s1", "s2"))
    assert excinfo.value is boom


def test_run_step_is_strictly_serialized_across_threads():
    config = _make_config()

    async def overlapping_body(controller, samples):
        controller.inflight += 1
        controller.max_inflight = max(controller.max_inflight, controller.inflight)
        try:
            await asyncio.sleep(0.05)
            return _committed_result(1)
        finally:
            controller.inflight -= 1

    seams = _make_seams(config, controller_body=overlapping_body)
    runtime = _make_runtime(config, seams)
    outcomes: list = []

    def call(samples):
        try:
            outcomes.append(("ok", runtime.run_step(samples)))
        except Exception as exc:  # noqa: BLE001 - recorded for the assertion
            outcomes.append(("err", exc))

    threads = [
        threading.Thread(target=call, args=(("t1", "t2"),)),
        threading.Thread(target=call, args=(("t3", "t4"),)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    assert sorted(tag for tag, _ in outcomes) == ["ok", "ok"]
    assert seams.controller.max_inflight == 1


def _background_loop():
    """A caller-owned loop running on its own thread (injected-loop seam)."""
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _run_loop():
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()

    thread = threading.Thread(target=_run_loop, daemon=True)
    thread.start()
    assert ready.wait(timeout=10)
    return loop, thread


def test_injected_loop_is_used_and_not_stopped_by_close():
    config = _make_config()
    seams = _make_seams(config, controller_result=_committed_result(2))
    loop, thread = _background_loop()
    try:
        runtime = _make_runtime(config, seams, loop=loop)
        assert runtime.run_step(("s1", "s2")) is not None
        assert seams.controller.observed_loops == [loop]
        runtime.close()
        assert runtime.teardown_confirmed is True
        assert loop.is_running()  # caller-owned: close() must not stop it
        runtime.close()  # idempotent
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)


def test_run_step_after_close_raises_runtime_error():
    config = _make_config()
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)
    runtime.close()
    with pytest.raises(RuntimeError):
        runtime.run_step(("s1", "s2"))


# ---------------------------------------------------------------------------
# close(): ordering, exception isolation, idempotency
# ---------------------------------------------------------------------------


def _expected_teardown_events():
    return [
        "rollout_worker.close",
        "generator.close",
        "trainer.close",
        "stop:rollout",
        "stop:generator",
        "stop:trainer",
    ]


def test_close_drains_actors_consumers_first_then_stops_meshes_in_order():
    config = _make_config()
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)
    runtime.run_step(("s1", "s2"))
    baseline = len(seams.events)
    assert runtime.teardown_confirmed is False
    runtime.close()
    assert runtime.teardown_confirmed is True
    assert seams.events[baseline:] == _expected_teardown_events()
    # Idempotent: a second close changes nothing.
    runtime.close()
    assert runtime.teardown_confirmed is True
    assert seams.events[baseline:] == _expected_teardown_events()
    assert seams.rollout_actor.close.calls and seams.trainer_actor.close.calls
    assert seams.generator_actor.close.calls


def test_close_isolates_a_failing_actor_close_and_still_tears_down_everything():
    config = _make_config()
    close_boom = RuntimeError("generator drain wedged")
    seams = _make_seams(config, generator_close_error=close_boom)
    runtime = _make_runtime(config, seams)
    baseline = len(seams.events)
    runtime.close()  # teardown errors are recorded/logged, not raised
    assert runtime.teardown_confirmed is False
    assert seams.events[baseline:] == _expected_teardown_events()
    assert seams.rollout_actor.close.calls
    assert seams.trainer_actor.close.calls
    runtime.close()
    assert seams.events[baseline:] == _expected_teardown_events()


def test_close_isolates_a_failing_mesh_stop_and_does_not_raise():
    config = _make_config()
    stop_boom = RuntimeError("mesh stop wedged")
    seams = _make_seams(config, mesh_stop_error=stop_boom)
    runtime = _make_runtime(config, seams)
    baseline = len(seams.events)
    runtime.close()
    assert runtime.teardown_confirmed is False
    actor_events = [e for e in seams.events[baseline:] if not str(e).startswith("stop:")]
    assert actor_events == _expected_teardown_events()[:3]
    assert [m.stop_calls for m in (seams.rollout_mesh, seams.generator_mesh, seams.trainer_mesh)] == [1, 1, 1]


def test_close_does_not_confirm_after_controller_failure():
    config = _make_config()
    seams = _make_seams(config)

    async def fail_close(budget):
        raise RuntimeError("controller drain failed")

    seams.controller.aclose = fail_close
    runtime = _make_runtime(config, seams)
    runtime.close()
    assert runtime.teardown_confirmed is False
    assert seams.trainer_mesh.stop_calls == 1


def test_close_before_any_step_is_a_noop_safe_teardown():
    config = _make_config()
    seams = _make_seams(config)
    runtime = _make_runtime(config, seams)
    runtime.close()
    runtime.close()
    teardown = [e for e in seams.events if e in _expected_teardown_events()]
    assert teardown == _expected_teardown_events()


# ---------------------------------------------------------------------------
# Bounded startup/shutdown: startup_timeout_seconds / shutdown_timeout_seconds
# ---------------------------------------------------------------------------


def _with_budgets(config, *, startup=None, shutdown=None):
    update = {}
    if startup is not None:
        update["startup_timeout_seconds"] = startup
    if shutdown is not None:
        update["shutdown_timeout_seconds"] = shutdown
    return config.model_copy(update={"resources": config.resources.model_copy(update=update)})


def test_construction_is_bounded_by_the_startup_budget_and_cancels_the_pending_start():
    config = _with_budgets(_make_config(), startup=0.05)
    seams = _make_seams(config)
    # The trainer engine init (a mesh-wide collective) wedges inline, like the
    # observed DCP resume load stall.
    seams.trainer_actor.initialize._hang = True

    started = time.monotonic()
    with pytest.raises(RuntimeError) as excinfo:
        _make_runtime(config, seams)
    elapsed = time.monotonic() - started

    message = str(excinfo.value)
    assert "startup timed out after 0.05s" in message
    assert "initializing trainer" in message  # the wedged phase is named
    assert elapsed < 5.0  # bounded: the constructor did not wait on the wedge
    # The pending _start was cancelled, not left running on the loop in the
    # background writing state.
    assert seams.trainer_actor.initialize.cancels >= 1
    # Abort order: the pending start was cancelled first, actors drained, and
    # every mesh still reached its owner cleanup exactly once.
    assert seams.rollout_actor.close.calls
    assert seams.generator_actor.close.calls
    assert seams.trainer_actor.close.calls
    for mesh in (seams.rollout_mesh, seams.generator_mesh, seams.trainer_mesh):
        assert mesh.stop_calls == 1


def test_close_uses_one_overall_shutdown_budget_and_still_stops_every_mesh():
    config = _with_budgets(_make_config(), shutdown=0.25)
    seams = _make_seams(config)
    for actor in (seams.rollout_actor, seams.generator_actor, seams.trainer_actor):
        actor.close._hang = True
    runtime = _make_runtime(config, seams)
    baseline = len(seams.events)

    started = time.monotonic()
    runtime.close()  # teardown errors are recorded, never raised
    elapsed = time.monotonic() - started

    # One overall budget bounds the whole teardown: three hanging closes did
    # NOT multiply the time (~0.75s+ if each got its own per-actor timeout),
    # and the wedged closes did not prevent the mesh stops.
    assert elapsed < 0.6
    # Every actor close was attempted exactly once, consumers first, and every
    # mesh stop was still invoked afterwards — the wedged phase is visible in
    # the recorded events without changing their order.
    assert seams.events[baseline:] == _expected_teardown_events()
    for actor in (seams.rollout_actor, seams.generator_actor, seams.trainer_actor):
        assert len(actor.close.calls) == 1
    for mesh in (seams.rollout_mesh, seams.generator_mesh, seams.trainer_mesh):
        assert mesh.stop_calls == 1
    # The wedged close tasks were cancelled, not leaked onto the loop.
    assert seams.trainer_actor.close.cancels >= 1
    runtime.close()  # idempotent after a bounded teardown
    assert runtime.teardown_confirmed is False


def test_close_does_not_confirm_when_one_generator_mesh_exceeds_deadline():
    config = _with_budgets(_make_config(generator_gpus=2), shutdown=0.1)
    seams = _make_seams(config, device_ids=None)
    seams.generator_meshes[1].stop = asyncio.Event().wait
    runtime = _make_runtime(config, seams)
    runtime.close()
    runtime.close()
    assert runtime.teardown_confirmed is False
    assert seams.trainer_mesh.stop_calls == seams.generator_meshes[0].stop_calls == 1


def test_close_does_not_confirm_after_outer_wait_times_out(monkeypatch, caplog):
    config = _with_budgets(_make_config(), shutdown=0.1)
    loop, thread = _background_loop()
    cancelled = threading.Event()
    try:
        runtime = _make_runtime(config, _make_seams(config), loop=loop)
        close_async = runtime._close_async

        async def late_result():
            confirmed = await close_async()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
            return confirmed

        monkeypatch.setattr(runtime, "_close_async", late_result)
        monkeypatch.setattr("titaninfra.rl.runtime.monarch._TEARDOWN_GRACE_SECONDS", 0)
        runtime.close()
        assert cancelled.wait(timeout=2)
        assert "close exceeded the shutdown budget" in caplog.text
        assert runtime.teardown_confirmed is False
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)


# ---------------------------------------------------------------------------
# Endpoint adapters: the controller seam reaches the actors verbatim
# ---------------------------------------------------------------------------


def test_controller_services_reach_actor_endpoints_verbatim():
    config = _make_config()
    seen: list = []

    async def body(controller, samples):
        trainer_service = seams.captured["trainer"]
        rollout_service = seams.captured["rollout"]
        generator_service = seams.captured["generator"]
        new_version = await trainer_service.train(("groups",), 3)
        seen.append(("train-return", new_version))
        await rollout_service.run_group("sample", "g-0", 2, 0)
        await generator_service.pause("wait", clear_cache=True)
        receipt = await trainer_service.publish_weights(new_version)
        await generator_service.verify_and_resume(new_version, receipt)
        await generator_service.probe(new_version)
        # Joint-resume seam: the checkpoint flush carries the mirrored
        # controller state plus whether the step produced an optimizer update.
        await trainer_service.save_checkpoint(
            {"policy_version": new_version, "data_cursor": 7, "step_serial": 1, "totals": {}},
            optimizer_updated=True,
        )
        # resume_state unwraps the trainer ValueMesh to the bare record.
        state = await trainer_service.resume_state()
        seen.append(("resume-state", state))
        # restore forwards (version, receipt) verbatim and returns the
        # generator's evidence unchanged.
        restored = await generator_service.restore(9, receipt)
        seen.append(("restore", restored))
        await generator_service.hibernate()
        await generator_service.wake_for_publish()
        await generator_service.complete_wakeup()
        return _committed_result(new_version)

    evidence = _verification(9, restore=True)
    seams = _make_seams(config, controller_body=body, restore_result=evidence)
    runtime = _make_runtime(config, seams)
    result = runtime.run_step(("s1", "s2"))
    assert result is not None
    assert ("train-return", 8) in seen  # canned actor value flowed back through the adapter
    assert ("resume-state", _FRESH_RESUME_STATE) in seen
    assert ("restore", evidence) in seen
    assert seams.trainer_actor.train.calls == [((("groups",), 3), {})]
    assert seams.rollout_actor.run_group.calls == [(("sample", "g-0", 2, 0), {})]
    assert seams.generator_actor.pause.calls == [(("wait",), {"clear_cache": True})]
    assert seams.trainer_actor.publish_weights.calls == [((8,), {})]
    assert seams.generator_actor.verify_and_resume.calls == [((8, _publish_receipt(8)), {})]
    assert seams.generator_actor.probe.calls == [((8,), {})]
    assert seams.trainer_actor.save_checkpoint.calls == [
        (
            ({"policy_version": 8, "data_cursor": 7, "step_serial": 1, "totals": {}},),
            {"optimizer_updated": True},
        )
    ]
    # One read at runtime startup, then the explicit adapter round-trip.
    assert seams.trainer_actor.resume_state.calls == [((), {}), ((), {})]
    assert seams.generator_actor.restore.calls == [((9, _publish_receipt(8)), {})]
    assert seams.generator_actor.hibernate.calls == [((), {})]
    assert seams.generator_actor.wake_for_publish.calls == [((), {})]
    assert seams.generator_actor.complete_wakeup.calls == [((), {})]


def _make_completion(request_id: str, version: int) -> Completion:
    return Completion(
        token_ids=(12, 13),
        behavior_logprobs=(-0.2, -0.3),
        finish_reason="stop",
        policy_version=version,
        message={"role": "assistant", "content": "ok"},
        request_id=request_id,
    )


def test_two_steps_propagate_versions_groups_and_completions_as_bare_values():
    """Real SyncController over the adapters: no ValueMesh may reach the domain.

    Regression for the two real-run P0s. A fake two-step run proves, end to
    end: the rollout seam hands the controller a bare ``RolloutGroup`` (the
    real run died on ``isinstance(group, RolloutGroup)`` against a
    ValueMesh); the trainer version arrives as an int on every consumer of
    it (rollout policy_version, verify_and_resume, probe); the receipt
    coming off the trainer's rank-0 ValueMesh is the bare receipt object;
    and the ``Completion`` produced inside a group survives verbatim.
    """

    def make_group(sample, group_id, group_size, policy_version):
        rollouts = tuple(
            Rollout(
                sample_id=sample.sample_id,
                policy_version=policy_version,
                status=RolloutStatus.COMPLETED,
                turns=(
                    Turn(
                        completion=_make_completion(f"{group_id}-{index}", policy_version),
                        prompt_token_ids=(5, 6),
                    ),
                ),
                reward=RubricOutput(reward=1.0 if index == 0 else 0.0),
            )
            for index in range(group_size)
        )
        return RolloutGroup(group_id=group_id, sample_id=sample.sample_id, rollouts=rollouts)

    config = _make_config(trainer_gpus=2, generator_gpus=1, rollout_workers=1)
    seams = _make_seams(
        config,
        train_result=lambda _groups, expected_version: expected_version + 1,
        rollout_result=make_group,
    )
    runtime = _make_runtime(
        config,
        seams,
        controller_factory=lambda rollout, trainer, generator, algorithm, initial_state=None: SyncController(
            rollout, trainer, generator, algorithm, initial_state=initial_state
        ),
    )

    first = runtime.run_step(
        (
            Sample(sample_id="s-1", messages=({"role": "user", "content": "first prompt"},)),
            Sample(sample_id="s-2", messages=({"role": "user", "content": "second prompt"},)),
        )
    )
    second = runtime.run_step(
        (
            Sample(sample_id="s-3", messages=({"role": "user", "content": "third prompt"},)),
            Sample(sample_id="s-4", messages=({"role": "user", "content": "fourth prompt"},)),
        )
    )

    # Both steps committed through the real controller transaction.
    assert first.state is RunState.COMMITTED
    assert first.committed_version == 1 and first.optimizer_updated
    assert first.accepted == _GROUP_SIZE * _NUM_PROMPTS
    assert second.state is RunState.COMMITTED
    assert second.committed_version == 2 and second.optimizer_updated

    # Version propagation as bare ints: rollouts ran under v0 then v1, the
    # generator verified and probed exactly the committed int versions.
    rollout_versions = [args[3] for args, _ in seams.rollout_actor.run_group.calls]
    assert rollout_versions == [0, 0, 1, 1]
    verify_versions = [args[0] for args, _ in seams.generator_actor.verify_and_resume.calls]
    assert verify_versions == [1, 2]
    probe_versions = [args[0] for args, _ in seams.generator_actor.probe.calls]
    assert probe_versions == [1, 2]
    train_versions = [args[1] for args, _ in seams.trainer_actor.train.calls]
    assert train_versions == [0, 1]

    # The receipt fan-out returned a per-rank ValueMesh; the controller's
    # verify call received the bare rank-0 receipt.
    receipts = [args[1] for args, _ in seams.generator_actor.verify_and_resume.calls]
    assert receipts == [_publish_receipt(1), _publish_receipt(2)]

    # Group/completion propagation: what the rollout endpoint returned is a
    # real RolloutGroup carrying the completion stamped with the policy
    # version it was sampled under — the exact object the controller consumed.
    returned_groups = seams.rollout_actor.run_group.results
    assert len(returned_groups) == 4
    for group, expected_version in zip(returned_groups, [0, 0, 1, 1], strict=True):
        assert isinstance(group, RolloutGroup)
        assert all(rollout.policy_version == expected_version for rollout in group.rollouts)
        completion = group.rollouts[0].turns[0].completion
        assert isinstance(completion, Completion)
        assert completion.policy_version == expected_version


def test_resume_with_real_controller_starts_at_n_without_replay():
    """End-to-end resume: a controller built with initial_state starts at N.

    RED until ``SyncController`` accepts the ``initial_state`` keyword. One
    step after resuming at N=2 must commit N+1 directly — no training during
    construction, no replay of steps 0..N-1.
    """

    def make_group(sample, group_id, group_size, policy_version):
        rollouts = tuple(
            Rollout(
                sample_id=sample.sample_id,
                policy_version=policy_version,
                status=RolloutStatus.COMPLETED,
                turns=(
                    Turn(
                        completion=_make_completion(f"{group_id}-{index}", policy_version),
                        prompt_token_ids=(5, 6),
                    ),
                ),
                reward=RubricOutput(reward=1.0 if index == 0 else 0.0),
            )
            for index in range(group_size)
        )
        return RolloutGroup(group_id=group_id, sample_id=sample.sample_id, rollouts=rollouts)

    resume_state = {
        "policy_version": 2,
        "data_cursor": 8,
        "step_serial": 2,
        "totals": {"accepted": 16, "excluded": 1, "pending": 0},
    }
    config = _make_config(trainer_gpus=2, generator_gpus=1, rollout_workers=1)
    seams = _make_seams(
        config,
        resume_state=resume_state,
        train_result=lambda _groups, expected_version: expected_version + 1,
        rollout_result=make_group,
        controller_factory_override=lambda rollout, trainer, generator, algorithm, *, initial_state: SyncController(
            rollout, trainer, generator, algorithm, initial_state=initial_state
        ),
    )
    runtime = _make_runtime(config, seams)

    # The resume transaction trained nothing.
    assert seams.trainer_actor.train.calls == []
    assert runtime.initial_state == resume_state

    result = runtime.run_step(
        (
            Sample(sample_id="s-1", messages=({"role": "user", "content": "first prompt"},)),
            Sample(sample_id="s-2", messages=({"role": "user", "content": "second prompt"},)),
        )
    )

    # A single step lands exactly at N+1: the controller started from the
    # handed-over initial state instead of replaying steps 0..N-1.
    assert result.state is RunState.COMMITTED
    assert result.committed_version == 3 and result.optimizer_updated
    assert len(seams.trainer_actor.train.calls) == 1
    rollout_versions = [args[3] for args, _ in seams.rollout_actor.run_group.calls]
    assert rollout_versions == [2, 2]
    verify_versions = [args[0] for args, _ in seams.generator_actor.verify_and_resume.calls]
    assert verify_versions == [3]
    runtime.close()


# ---------------------------------------------------------------------------
# TrainerServiceFactory: picklable, per-rank service construction
# ---------------------------------------------------------------------------


def test_trainer_service_factory_is_frozen_and_picklable():
    config = _make_config()
    factory = TrainerServiceFactory(config, _HF_CKPT_PATH)
    clone = pickle.loads(pickle.dumps(factory))
    assert clone == factory
    assert clone is not factory
    with pytest.raises(dataclasses.FrozenInstanceError):
        factory.hf_ckpt_path = "/other"


def test_trainer_service_factory_builds_a_fresh_service_per_rank():
    config = _make_config()
    factory = TrainerServiceFactory(config, _HF_CKPT_PATH)
    first = factory.build()
    second = pickle.loads(pickle.dumps(factory)).build()
    assert isinstance(first, RLTrainerService)
    assert isinstance(second, RLTrainerService)
    assert first is not second


# ---------------------------------------------------------------------------
# Static guards: lazy heavy imports, no TitanRL Controller copy, smoke wiring
# ---------------------------------------------------------------------------


_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUNTIME_MODULE = "titaninfra.rl.runtime.monarch"
_HEAVY_BACKENDS = ("torch", "vllm", "monarch", "torchtitan", "torchstore", "verl")
# Upstream modules the real spawn path may reuse (Config-free provisioning and
# the elastic env setup). Anything else under torchtitan.rl is TitanRL
# controller code and must not be copied in.
_ALLOWED_TORCHTITAN_RL_IMPORTS = frozenset(
    {
        "torchtitan.rl.actors.monarch.provisioning",
        "torchtitan.rl.actors.monarch.torch_elastic",
    }
)


def _module_source(module_name: str) -> tuple[str, str]:
    spec = importlib.util.find_spec(module_name)
    assert spec is not None and spec.origin, f"{module_name} must exist as an importable module"
    return spec.origin, Path(spec.origin).read_text(encoding="utf-8")


def _top_level_imports(tree):
    """Module-level import statements only (mirrors the facade boundary test).

    Imports inside function/method bodies are deliberately not collected:
    that is exactly where heavy backends must live in this module.
    """
    modules: list[str] = []
    for node in tree.body:
        if isinstance(node, Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ImportFrom) and node.module and node.level == 0:
            modules.append(node.module)
    return modules


def test_runtime_module_imports_heavy_backends_lazily():
    origin, source = _module_source(_RUNTIME_MODULE)
    tree = parse(source, filename=origin)
    violations = [m for m in _top_level_imports(tree) if m.split(".")[0] in _HEAVY_BACKENDS]
    assert not violations, (
        f"titaninfra.rl.runtime.monarch must import monarch/torch/torchtitan inside the "
        f"real spawn path, not at module level: {violations}"
    )


def test_runtime_reuses_provisioning_and_sync_controller_only():
    origin, source = _module_source(_RUNTIME_MODULE)
    tree = parse(source, filename=origin)
    modules = _top_level_imports(tree)
    runtime_imports = {m for m in modules if m == _RUNTIME_MODULE or m.startswith("titaninfra.rl.")}
    assert "titaninfra.rl.scheduling.controller" in runtime_imports, (
        "the runtime must drive titaninfra.rl.scheduling.controller.SyncController, not a copy"
    )
    banned = [m for m in modules if m.startswith("torchtitan.rl.") and m not in _ALLOWED_TORCHTITAN_RL_IMPORTS]
    assert not banned, (
        f"titaninfra.rl.runtime.monarch must not copy the TitanRL controller "
        f"(allowed torchtitan.rl imports: {sorted(_ALLOWED_TORCHTITAN_RL_IMPORTS)}): {banned}"
    )


# ---------------------------------------------------------------------------
# Reserved remote acceptance (GPU dev node only)
# ---------------------------------------------------------------------------


REMOTE_SPAWN_CASE_ID = "P2-MONARCH-SPAWN-SMOKE"


@pytest.mark.skip(
    reason=(
        f"{REMOTE_SPAWN_CASE_ID} is reserved for the real GPU dev node. The CPU "
        "suite must not pretend to verify real Monarch mesh spawn; the executable "
        "remote smoke lives outside this public snapshot."
    )
)
def test_real_monarch_spawn_remote_case():
    """Remote-only acceptance reservation for the runtime spawn seam.

    Preconditions: GPU dev node with the locked monarch/torchtitan environment;
    at least four GPUs (GPU 0 stays off the run).

    Assertions (all implemented by the smoke):
    * real CPU rollout mesh via ``spawn_cpu_procs`` answers endpoints;
    * trainer mesh is masked to GPUs 1,2 and the generator mesh to GPU 3 via
      ``plan_device_ids`` + ``PerHostProvisioner``;
    * ``setup_torch_elastic_env`` gives both trainer ranks ``WORLD_SIZE=2``,
      ranks {0,1} and one shared ``MASTER_ADDR``/``MASTER_PORT``;
    * two concurrent ``ping`` calls on one actor overlap (max inflight 2);
    * a ``RuntimeError`` raised inside a concurrent endpoint reaches the
      calling future with its message intact;
    * ``stop_meshes`` stops every mesh once, post-stop endpoint calls fail, a
      second stop is a no-op, and the Monarch client shuts down with nothing
      left behind. No model is built or written; no vLLM server is started.
    """
    raise AssertionError("reserved remote case must be run on the GPU dev node via the external smoke harness")
