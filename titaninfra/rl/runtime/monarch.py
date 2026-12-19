"""Monarch-backed runtime for the synchronous P2 RL run (design §6).

This module is the single heavy seam behind the synchronous
:class:`titaninfra.rl.trainer.RLTrainer` facade, imported lazily by the
facade's default runtime factory. It provisions the Monarch proc meshes,
spawns the thin actors, wires the synchronous controller, and bridges the
facade's synchronous ``run_step``/``close`` calls onto one private event
loop. It is imported only when a real run starts, so heavy backends
(Monarch, torchtitan, torch, transformers, vLLM) are imported lazily inside
the real spawn/build functions and never at module level.

Topology (single node, one host):

* rollout worker mesh — CPU procs on the controller host (upstream
  ``spawn_cpu_procs``), sized by ``resources.rollout_workers``;
* environment mesh — only for an ``ActorEnvironmentConfig`` recipe: the
  config's ``workers`` CPU procs hosting the environment actor, spawned
  before the rollout actor that holds its handle; inline recipes spawn no
  env mesh at all;
* trainer mesh — ``resources.trainer_gpus`` GPU procs;
* generator mesh — ``resources.generator_gpus`` GPU procs (P2: one
  generator).

GPU devices are planned by the pure :func:`plan_device_ids` and handed out by
upstream :class:`PerHostProvisioner`, so a recipe can pin the run off GPU 0
(default single-node planning still starts at device 0). The GPU meshes get
the torch-elastic rendezvous env from upstream ``setup_torch_elastic_env``.
The real spawn helpers live in ``torchtitan.rl.actors.monarch.provisioning``
(Config-free parts only) and ``...torch_elastic``; nothing from the TitanRL
controller (``torchtitan.rl.actors.system`` / ``torchtitan.rl.controller`` /
``torchtitan.rl.trainer``) is used — the transaction state machine is
:titaninfra.rl.scheduling.controller.SyncController`, driven through thin endpoint
adapters.

All actors are spawned with picklable factories (see
``titaninfra.rl.runtime.actors``): the multi-rank trainer actor builds its
``TrainerService`` per rank, the generator factory builds the
``(GeneratorService, VLLMServerProcess)`` pair on the generator rank (the
server process owns locks and is never shipped across the boundary), the
rollout factory receives the generator actor handle as a spawn keyword, and
— for an ``ActorEnvironmentConfig`` recipe only — the environment factory
builds the ``EnvironmentSessionService`` on the env rank (resolving the
trusted ``environment.factory`` there) while the rollout factory receives
the environment actor handle and the configured ``workers`` count as spawn
keywords, so a rollout-side client can pin each session to one environment
worker without guessing the mesh shape. After
the spawns the runtime brings the services up explicitly — trainer
``initialize`` (fan-out: engine init is a mesh-wide collective) and generator
``start`` (fan-out: vLLM server up plus born evidence). The runtime reads the
trainer's committed barrier before generator startup; a nonzero resume version
triggers one current-weight publish plus GeneratorService.restore before the
controller receives that same initial state.

Monarch messaging shapes are honored, never flattened silently: ``.call``
fans out and awaits to a ``ValueMesh`` (the trainer's version/receipt is read
off rank 0 via ``.get(0)`` after full-rank participation), the generator seam
addresses a deterministic rank-0 slice with ``call_one`` and sees bare domain
values, and the rollout seam is a
:class:`~titaninfra.rl.services.rollout_router.RolloutGroupRouter` that routes
each controller group to exactly one rollout rank by the group id's trailing
index (``index % resources.rollout_workers``) with ``run_group.call_one``; a
fan-out there would duplicate every group on every rank. The rollout mesh is
one Monarch mesh with ``resources.rollout_workers`` procs, owned and closed as
one object.

No reward, sampling, loss, checkpointing or routing logic lives here — this
module only moves bytes of orchestration; every domain decision stays in the
landed services and the controller.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import importlib
import logging
import threading
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from titaninfra.monitoring.lifecycle import RunIdentity
from titaninfra.rl.backends.vllm.config import DEFAULT_SERVER_MAX_MODEL_LEN
from titaninfra.rl.config import (
    ActorEnvironmentConfig,
    AsyncConfig,
    FunctionRubricConfig,
    MessageEnvironmentConfig,
    PipelinedConfig,
    RLConfig,
    ScheduleMode,
    VLLMConfig,
)
from titaninfra.rl.diagnostics.train_metrics import combine_rank_metrics
from titaninfra.rl.expert_replay import ExpertReplayConfig
from titaninfra.rl.gym.config import normalize_trusted_path
from titaninfra.rl.rubrics.composed import (
    ComposedRewardFn,
    GroupRewardFn,
    ResolvedGroupTerm,
    ResolvedRewardTerm,
)
from titaninfra.rl.scheduling.async_controller import AsyncController
from titaninfra.rl.scheduling.controller import ControllerStateError, SyncController
from titaninfra.rl.scheduling.pipelined import PipelinedController
from titaninfra.rl.types import Sample

__all__ = [
    "EnvironmentActorFactory",
    "GeneratorServiceFactory",
    "MonarchRuntime",
    "RolloutServiceFactory",
    "TrainerServiceFactory",
    "build_runtime",
    "plan_device_ids",
    "plan_role_device_ids",
    "stop_meshes",
]

logger = logging.getLogger(__name__)

_STOPPED_MESH_IDS: dict[int, Any] = {}
"""Identity registry of meshes already stopped by :func:`stop_meshes`.

Keyed by ``id()`` with a strong reference to the mesh so ids can never be
recycled while an entry lives. A mesh whose stop failed is NOT recorded, so
a later call retries it.
"""

_NCCL_MULTI_RANK_GPU_ENV: tuple[str, str] = ("NCCL_MULTI_RANK_GPU_ENABLE", "1")
"""Experimental NCCL switch (name, value) for co-located same-GPU ranks.

NCCL 2.30+ aborts a communicator whose ranks share one GPU unless this
variable opts in. The co-located schedule runs one trainer rank and one
vLLM server on the same card, so both GPU roles carry it. It is shared by
every role's bootstrap env and the vLLM server launch contract so the two
sides can never drift apart.
"""

_PIPELINE_SYNC_API_REFUSAL = (
    "the pipelined runtime does not run synchronous steps: drive the "
    "on-policy pipeline through prepare_step/commit_prepared/wait_checkpoint"
)
"""Refusal text for a direct ``run_step`` on a pipelined runtime.

Mirrors the ``PipelinedController`` refusal so the error names the pipeline
operations regardless of whether the call is rejected at the runtime bridge
or inside the controller.
"""


# ---------------------------------------------------------------------------
# Pure device planning
# ---------------------------------------------------------------------------


def plan_device_ids(total_gpus: int, device_ids: Sequence[str] | None = None) -> list[str]:
    """Pick ``total_gpus`` device ids for the run, in hand-out order.

    Pure: no CUDA queries, no environment reads. ``device_ids=None`` plans
    the zero-based ``"0".."total_gpus-1"`` range. An explicit list (e.g.
    ``["1", "2", "3"]`` to keep GPU 0 for the host) is validated and its
    first ``total_gpus`` entries are taken in order. The input sequence is
    never mutated. Raises ``ValueError`` on bad input.
    """
    if isinstance(total_gpus, bool) or not isinstance(total_gpus, int):
        raise ValueError(f"total_gpus must be an integer, got {total_gpus!r}")
    if total_gpus < 1:
        raise ValueError(f"total_gpus must be >= 1, got {total_gpus!r}")
    if device_ids is None:
        return [str(index) for index in range(total_gpus)]
    ids = list(device_ids)
    if len(ids) < total_gpus:
        raise ValueError(f"need {total_gpus} device ids, got {len(ids)}: {device_ids!r}")
    for device_id in ids:
        if not isinstance(device_id, str) or not device_id:
            raise ValueError(f"device ids must be non-empty strings, got {device_ids!r}")
    return ids[:total_gpus]


def plan_role_device_ids(
    device_ids: Sequence[str],
    trainer_gpus: int,
    generator_gpus: int,
    *,
    colocate_generators: bool = False,
) -> tuple[list[str], list[str]]:
    """Split a validated device plan into trainer and one-GPU replica assignments."""
    ids = list(device_ids)
    required = max(trainer_gpus, generator_gpus) if colocate_generators else trainer_gpus + generator_gpus
    if len(ids) != required:
        raise ValueError(
            f"role planning needs exactly {required} devices, got {len(ids)}"
        )
    trainer_ids = ids[:trainer_gpus]
    generator_ids = ids[:generator_gpus] if colocate_generators else ids[trainer_gpus:]
    if len(generator_ids) != generator_gpus:
        raise ValueError(
            f"generator plan needs {generator_gpus} devices, got {generator_ids!r}"
        )
    return trainer_ids, generator_ids


def _merge_role_bootstrap_env(
    device_mask: Mapping[str, str], *, colocate_generators: bool
) -> dict[str, str]:
    """Merge a provisioned device mask with the co-located NCCL switch.

    Every GPU role's ``bootstrap_command`` env goes through this one helper
    so the trainer and generator meshes cannot diverge on the switch. Only
    the co-located schedule sets ``NCCL_MULTI_RANK_GPU_ENABLE=1``: it runs
    one trainer rank and one vLLM server per card, and NCCL 2.30+ refuses by
    default to let two ranks share a GPU (the first weight-publish
    communicator dies in init with the multiple-ranks-per-device check).
    Static disjoint roles keep exactly the provisioned mask and never add or
    override the variable.

    Per NVIDIA's NCCL user guide the variable is experimental (2.30+) and
    only lifts the sharing check — it does NOT make sharing safe. The card
    must still fit both processes' NCCL resources (channels/SMs alongside
    the resident training and inference allocations) or the collective can
    hang; setting it is an opt-in acknowledgement of that, not a guarantee
    that publish succeeds.
    """
    env = dict(device_mask)
    if colocate_generators:
        env[_NCCL_MULTI_RANK_GPU_ENV[0]] = _NCCL_MULTI_RANK_GPU_ENV[1]
    return env


# ---------------------------------------------------------------------------
# Mesh teardown
# ---------------------------------------------------------------------------

_TEARDOWN_GRACE_SECONDS = 5.0
"""Outer anti-wedge margin for a submitted teardown coroutine.

The teardown bounds itself to the shutdown budget through a shared deadline;
this grace only covers a loop so stuck it cannot even start the coroutine, and
is never reached on the cooperative path.
"""

_CONTROLLER_CLOSE_FLOOR_SECONDS = 0.1
"""Floor for the controller-close share of the one shutdown budget.

An already-spent budget still hands the controller's ``aclose`` this small
positive timeout so it can cancel-and-abandon its in-flight work instead of
raising on a non-positive one; it never extends a healthy close, which is
bounded by the real remaining budget.
"""


_MESH_STOP_TIMEOUT_SECONDS = 20.0
"""Bound driver waits below Monarch's 30-second proc shutdown watchdog."""


async def _await_with_deadline(awaitable: Awaitable[Any], deadline: float | None) -> Any:
    """Await ``awaitable`` bounded by an absolute loop-time ``deadline``.

    ``deadline=None`` keeps the legacy unbounded contract. Otherwise the
    backing task is always *started* — even with no budget left it gets one
    loop turn, so a best-effort side effect such as a mesh ``stop()`` request
    still fires — and then abandoned at the deadline: on timeout the task is
    cancelled best-effort and :class:`asyncio.TimeoutError` raises, so the
    caller records the item and continues teardown instead of waiting forever
    behind a wedged callee.
    """
    if deadline is None:
        return await awaitable
    task = asyncio.ensure_future(awaitable)
    remaining = deadline - asyncio.get_running_loop().time()
    try:
        if remaining <= 0:
            await asyncio.sleep(0)
        else:
            await asyncio.wait((task,), timeout=remaining)
        if task.done():
            return task.result()
        raise asyncio.TimeoutError("teardown deadline exhausted")
    finally:
        if not task.done():
            task.cancel()
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())


async def stop_meshes(
    meshes: Iterable[Any], *, deadline: float | None = None
) -> list[tuple[Any, BaseException]]:
    """Stop every mesh once, isolating a single mesh's failure.

    Idempotent: meshes already stopped (by this function) are skipped. A
    mesh whose ``stop()`` raises is NOT marked stopped, so a later call
    retries it. Every mesh is attempted even after failures; the
    ``(mesh, exception)`` pairs are returned for the caller to log — never
    raised — because teardown must not mask an earlier error.

    Independent stops share the remaining budget, capped below Monarch's
    proc watchdog. Even an exhausted deadline permits one loop turn to
    dispatch each cleanup request.
    """
    if deadline is not None:
        deadline = min(deadline, asyncio.get_running_loop().time() + _MESH_STOP_TIMEOUT_SECONDS)

    async def stop_one(mesh):
        try:
            await _await_with_deadline(mesh.stop(), deadline)
        except Exception as exc:
            return mesh, exc
        _STOPPED_MESH_IDS[id(mesh)] = mesh
        return None

    pending = {id(mesh): mesh for mesh in meshes if id(mesh) not in _STOPPED_MESH_IDS}
    results = await asyncio.gather(*(stop_one(mesh) for mesh in pending.values()))
    return [failure for failure in results if failure is not None]


# ---------------------------------------------------------------------------
# Picklable per-rank service factories
# ---------------------------------------------------------------------------


def _require_ckpt_path(hf_ckpt_path: str | None) -> str:
    if not isinstance(hf_ckpt_path, str) or not hf_ckpt_path:
        raise ValueError(
            "the Monarch runtime needs a resolved hf_ckpt_path (non-empty "
            f"string) to build the on-rank services, got {hf_ckpt_path!r}"
        )
    return hf_ckpt_path


@dataclasses.dataclass(frozen=True, slots=True)
class TrainerServiceFactory:
    """Picklable spawn argument of the multi-rank ``TrainerActor``.

    Carries only the frozen recipe and the pinned HF snapshot path; every
    trainer rank unpickles it and builds its own ``TrainerService`` via
    :meth:`build` (nothing initialized crosses the process boundary).
    """

    config: RLConfig
    hf_ckpt_path: str
    run_identity: RunIdentity | None = None

    def __post_init__(self) -> None:
        _require_ckpt_path(self.hf_ckpt_path)

    def build(self) -> Any:
        from titaninfra.rl.services.trainer import TrainerService

        return TrainerService(
            self.config,
            self.hf_ckpt_path,
            generator_configs=_generator_configs(self.config),
        )


def _resolve_trusted_path(path: str, *, what: str) -> Any:
    """Resolve a trusted ``"module:attr"`` path (facade resolver shape).

    Legacy ``titaninfra.rl.{rl_gym,if_gym}`` gym paths are normalized to the
    canonical ``titaninfra.rl.gym`` home first, so historical resolved configs
    keep resolving without compatibility modules.
    """
    path = normalize_trusted_path(path)
    module_name, sep, attr_path = path.partition(":")
    if not sep or not module_name or not attr_path:
        raise ValueError(f"{what} must be a trusted 'module:attr' path, got {path!r}")
    target: Any = importlib.import_module(module_name)
    for attr in attr_path.split("."):
        target = getattr(target, attr)
    return target


_MODEL_TEMPLATE_FAMILIES = {
    "kimi_k2_7": "kimi_vl",
    "inkling2_loop": "inkling2_loop",
    "kimi_vl": "kimi_vl",
}


def _validate_renderer_family(model_family: str, selected: str) -> str:
    expected = _MODEL_TEMPLATE_FAMILIES.get(model_family)
    if expected is None:
        raise NotImplementedError(
            f"no pure-Python template mapping for model family {model_family!r}"
        )
    if selected != expected:
        raise ValueError(
            f"renderer.family={selected!r} does not match model family "
            f"{model_family!r}; expected {expected!r}"
        )
    return selected


def _resolve_renderer_family(config: RLConfig) -> str:
    return _validate_renderer_family(config.model.family, config.renderer.family)


def _with_renderer_stop_policy(
    config: VLLMConfig, renderer: Any
) -> VLLMConfig:
    family_stops = tuple(renderer.stop_token_ids)
    if config.stop_token_ids:
        if config.stop_token_ids != family_stops:
            raise ValueError(
                f"generator.stop_token_ids={config.stop_token_ids!r} conflict with "
                f"renderer family stop policy {family_stops!r}"
            )
        return config
    return config.model_copy(update={"stop_token_ids": family_stops})


def _build_renderer(
    hf_ckpt_path: str, *, model_family: str, renderer_family: str
) -> Any:
    """Build the explicitly mapped native renderer from the pinned snapshot."""
    from titaninfra.data.sft_utils import load_tokenizer
    from titaninfra.rl.environments.renderer import renderer_for_family

    selected = _validate_renderer_family(model_family, renderer_family)
    tokenizer = load_tokenizer(hf_ckpt_path, trust_remote_code=True)
    return renderer_for_family(tokenizer, selected)


def _replica_generator_config(config: RLConfig, index: int) -> VLLMConfig:
    """Derive one replica's client config from the recipe's base URL."""
    parts = urlsplit(config.generator.base_url)
    if parts.port is None:
        raise ValueError(
            "generator.base_url must carry an explicit port for the runtime's "
            f"default server spec, got {config.generator.base_url!r}"
        )
    port = parts.port + index
    if port > 65535:
        raise ValueError(f"generator replica port {port} exceeds 65535")
    netloc = f"{parts.netloc.rsplit(':', 1)[0]}:{port}"
    base_url = urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    return config.generator.model_copy(update={"base_url": base_url})


def _generator_configs(config: RLConfig) -> tuple[VLLMConfig, ...]:
    return tuple(
        _replica_generator_config(config, index)
        for index in range(config.resources.generator_gpus)
    )


def _resolve_rubric_callables(config: RLConfig) -> tuple[Any, Any]:
    """Resolve the recipe's rubric into ``(reward_fn, group_reward_fn)``.

    A legacy :class:`FunctionRubricConfig` keeps the exact existing
    resolution — the trusted ``rubric.fn`` callable and no group callable. A
    composite rubric resolves every trusted term path on the rollout worker:
    per-sibling terms build a :class:`ComposedRewardFn` (``None`` when only
    the group term is configured), and the group term builds a
    :class:`GroupRewardFn` carrying the per-sibling weight sum (``None`` when
    no group term is configured).
    """
    rubric = config.rubric
    if isinstance(rubric, FunctionRubricConfig):
        return _resolve_trusted_path(rubric.fn, what="rubric.fn"), None
    terms = tuple(
        ResolvedRewardTerm(
            path=term.fn,
            fn=_resolve_trusted_path(term.fn, what=f"rubric.terms[{index}].fn"),
            weight=term.weight,
        )
        for index, term in enumerate(rubric.terms)
    )
    reward_fn = ComposedRewardFn(terms) if terms else None
    group_fn = None
    if rubric.group is not None:
        group = ResolvedGroupTerm(
            path=rubric.group.fn,
            fn=_resolve_trusted_path(rubric.group.fn, what="rubric.group.fn"),
            weight=rubric.group.weight,
        )
        group_fn = GroupRewardFn(group=group, term_weight_sum=sum(term.weight for term in terms))
    return reward_fn, group_fn


@dataclasses.dataclass(frozen=True, slots=True)
class RolloutServiceFactory:
    """Picklable spawn argument of the ``RolloutWorkerActor``.

    Builds the per-rank ``RolloutService``: the renderer is constructed from
    the pinned HF snapshot on the worker rank, the trusted rollout/reward
    (or message-environment factory/reward) paths resolve there, and the
    generator arrives as the actor's ``generator`` keyword (wrapped in the
    rollout-side client by the actor). The rubric resolves through
    :func:`_resolve_rubric_callables` — a legacy function rubric keeps its
    single ``reward_fn`` and no group callable, a composite rubric wires
    ``ComposedRewardFn`` / ``GroupRewardFn`` — identically for the function
    and message environment branches.

    Environment actor mode (``ActorEnvironmentConfig``) requires the
    ``environment`` keyword — the shared rollout-side session client the
    actor wrapped from the env actor handle — and builds one fresh
    ``ActorMessageEnv`` adapter per sibling over it; the trusted
    ``environment.factory`` is NOT resolved here (it resolves on the env
    worker inside ``EnvironmentActorFactory.build``). Inline modes reject a
    non-``None`` ``environment`` as a wiring error.
    """

    config: RLConfig
    hf_ckpt_path: str
    run_identity: RunIdentity | None = None

    def __post_init__(self) -> None:
        _require_ckpt_path(self.hf_ckpt_path)
        _resolve_renderer_family(self.config)

    def build(self, *, generator: Any, environment: Any | None = None) -> Any:
        from titaninfra.rl.services.rollout import RolloutService

        environment_config = self.config.environment
        actor_mode = isinstance(environment_config, ActorEnvironmentConfig)
        if actor_mode and environment is None:
            raise ValueError(
                "actor environment mode requires the environment actor handle "
                "(pass environment=<actor mesh> at spawn time)"
            )
        if not actor_mode and environment is not None:
            raise ValueError(
                "an inline environment does not accept the environment actor "
                "handle; only ActorEnvironmentConfig spawns an environment actor"
            )
        renderer = _build_renderer(
            self.hf_ckpt_path,
            model_family=self.config.model.family,
            renderer_family=_resolve_renderer_family(self.config),
        )
        if self.config.renderer.family == "inkling2_loop":
            renderer.reasoning_effort = self.config.renderer.reasoning_effort
            renderer.system_instruction = self.config.renderer.system_instruction
        if actor_mode:
            from titaninfra.rl.environments.actor import ActorMessageEnv

            def environment_factory() -> Any:
                # One fresh adapter per sibling over the one shared client;
                # the rollout service binds the sibling root request id.
                return ActorMessageEnv(environment)

            reward_fn, group_reward_fn = _resolve_rubric_callables(self.config)
            return RolloutService(
                renderer,
                generator,
                None,
                reward_fn,
                config=environment_config,
                max_concurrent_rollouts=self.config.resources.max_concurrent_rollouts,
                max_prompt_tokens=self.config.rollout.max_prompt_tokens,
                message_mask=self.config.rollout.message_mask,
                block_metrics=self.config.diagnostics.block_metrics,
                environment_factory=environment_factory,
                group_reward_fn=group_reward_fn,
            )
        if isinstance(environment_config, MessageEnvironmentConfig):
            environment_factory = _resolve_trusted_path(
                environment_config.factory, what="environment.factory"
            )
            reward_fn, group_reward_fn = _resolve_rubric_callables(self.config)
            return RolloutService(
                renderer,
                generator,
                None,
                reward_fn,
                config=environment_config,
                max_concurrent_rollouts=self.config.resources.max_concurrent_rollouts,
                max_prompt_tokens=self.config.rollout.max_prompt_tokens,
                message_mask=self.config.rollout.message_mask,
                block_metrics=self.config.diagnostics.block_metrics,
                environment_factory=environment_factory,
                group_reward_fn=group_reward_fn,
            )
        rollout_fn = _resolve_trusted_path(self.config.environment.rollout_fn, what="environment.rollout_fn")
        reward_fn, group_reward_fn = _resolve_rubric_callables(self.config)
        return RolloutService(
            renderer,
            generator,
            rollout_fn,
            reward_fn,
            config=self.config.environment,
            max_concurrent_rollouts=self.config.resources.max_concurrent_rollouts,
            max_prompt_tokens=self.config.rollout.max_prompt_tokens,
            message_mask=self.config.rollout.message_mask,
                block_metrics=self.config.diagnostics.block_metrics,
            group_reward_fn=group_reward_fn,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class EnvironmentActorFactory:
    """Picklable spawn argument of the ``EnvironmentActor``.

    Carries only the frozen recipe; the single env rank unpickles it and
    builds its own ``EnvironmentSessionService`` via :meth:`build`. The
    trusted ``environment.factory`` resolves HERE — on the env worker —
    never in the rollout worker, so the rollout side only ever holds the
    actor handle.
    """

    config: RLConfig
    run_identity: RunIdentity | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.config.environment, ActorEnvironmentConfig):
            raise ValueError(
                "EnvironmentActorFactory requires an ActorEnvironmentConfig "
                f"environment, got {type(self.config.environment).__name__}"
            )

    def build(self) -> Any:
        from titaninfra.rl.services.environment import EnvironmentSessionService

        environment = self.config.environment
        if not isinstance(environment, ActorEnvironmentConfig):
            # Unreachable through __post_init__; kept as a loud guard against
            # a hand-built clone drifting from the validated shape.
            raise ValueError(
                "EnvironmentActorFactory requires an ActorEnvironmentConfig "
                f"environment, got {type(environment).__name__}"
            )
        factory = _resolve_trusted_path(environment.factory, what="environment.factory")
        return EnvironmentSessionService(factory)


@dataclasses.dataclass(frozen=True, slots=True)
class GeneratorServiceFactory:
    """Picklable spawn argument of the ``GeneratorActor``.

    ``build()`` constructs the ``(GeneratorService, VLLMServerProcess)`` pair
    on the generator rank: the native parser and its stop policy are built from
    the pinned HF snapshot there, and the server process — which owns locks and subprocess
    state — is created here, never shipped across the boundary. The factory
    itself carries only the client config, the snapshot path, the plain
    launch spec (command/port/env strings) and the optional expert-replay
    spec, which is forwarded verbatim to the service (and from there to the
    generate client, including across production re-aliasing).
    """

    vllm_config: VLLMConfig
    hf_ckpt_path: str
    model_family: str
    renderer_family: str
    server_command: tuple[str, ...]
    server_port: int
    server_env: tuple[tuple[str, str], ...] = ()
    expert_replay: ExpertReplayConfig | None = None
    run_identity: RunIdentity | None = None
    replica_index: int | None = None
    monitor_config: Any = None
    weights: Any = None
    final_version: int | None = None

    def __post_init__(self) -> None:
        _require_ckpt_path(self.hf_ckpt_path)
        _validate_renderer_family(self.model_family, self.renderer_family)
        if (
            not isinstance(self.server_command, tuple)
            or not self.server_command
            or any(not isinstance(part, str) or not part for part in self.server_command)
        ):
            raise ValueError(f"server_command must be a non-empty tuple of strings, got {self.server_command!r}")
        if isinstance(self.server_port, bool) or not isinstance(self.server_port, int):
            raise ValueError(f"server_port must be an int, got {self.server_port!r}")
        if self.expert_replay is not None and not isinstance(self.expert_replay, ExpertReplayConfig):
            raise ValueError(
                f"expert_replay must be an ExpertReplayConfig or None, got {self.expert_replay!r}"
            )

    def build(self) -> tuple[Any, Any]:
        from titaninfra.rl.runtime.actors import VLLMServerProcess
        from titaninfra.rl.services.generator import GeneratorService

        renderer = _build_renderer(
            self.hf_ckpt_path,
            model_family=self.model_family,
            renderer_family=self.renderer_family,
        )
        vllm_config = _with_renderer_stop_policy(self.vllm_config, renderer)
        service = GeneratorService(
            vllm_config,
            detokenize=renderer.detokenize,
            parse_completion=renderer.parse_completion,
            expert_replay=self.expert_replay,
            weights=self.weights,
            final_version=self.final_version,
        )
        server = VLLMServerProcess(
            list(self.server_command),
            port=self.server_port,
            env=dict(self.server_env),
        )
        return service, server


def _default_generator_server_spec(
    config: RLConfig, hf_ckpt_path: str, replica_index: int = 0
) -> tuple[tuple[str, ...], int, tuple[tuple[str, str], ...]]:
    """Default dev-mode ``vllm serve`` launch spec for the P2 generator.

    The flags follow the locked vLLM 0.33.1 server build; the pinned HF
    snapshot doubles as the served model path and the client ``base_url``
    port as the server port. The CUDA mask is NOT set here — it comes from the generator proc
    mesh's bootstrap env, and the server subprocess inherits it. Co-located
    runs additionally set ``NCCL_MULTI_RANK_GPU_ENABLE=1`` on this launch
    contract (the same switch as the role bootstrap envs): the server joins
    the weight-publish communicator that shares its card with a trainer
    rank, and the env must be self-consistent even though the subprocess
    would also inherit it. Static disjoint specs keep only
    ``VLLM_SERVER_DEV_MODE=1``.
    """
    generator_config = _replica_generator_config(config, replica_index)
    port = urlsplit(generator_config.base_url).port
    if port is None:  # The replica helper already enforces this contract.
        raise ValueError("generator replica requires an explicit HTTP port")
    replica_count = config.resources.generator_gpus
    max_concurrent = config.resources.max_concurrent_rollouts
    derived_num_seqs = (max_concurrent + replica_count - 1) // replica_count
    max_num_seqs = config.generator.max_num_seqs or derived_num_seqs
    shares_trainer_card = (
        config.resources.colocate_generators
        and replica_index < config.resources.trainer_gpus
    )
    gpu_memory_utilization = (
        config.resources.colocated_gpu_memory_utilization
        if shares_trainer_card
        else config.generator.gpu_memory_utilization
    )
    executable = "vllm"
    if config.model.family == "inkling2_loop":
        import os
        from pathlib import Path

        raw = os.getenv("TITANINFRA_INKLING2_RAW")
        if not raw or not (Path(raw) / "hf_quant_config.json").is_file():
            raise ValueError("TITANINFRA_INKLING2_RAW must point to the original packed Mini snapshot")
        hf_ckpt_path = raw
        executable = os.environ.get("TITANINFRA_INKLING2_VLLM", executable)
    command = (
        executable,
        "serve",
        hf_ckpt_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--trust-remote-code",
        "--enable-scale-out",
        "--logprobs-mode",
        "processed_logprobs",
        "--max-model-len",
        str(config.generator.max_model_len or DEFAULT_SERVER_MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-num-seqs",
        str(max_num_seqs),
        "--weight-transfer-config",
        f'{{"backend":"{config.weights.backend}"}}',
    ) + (
        ("--enforce-eager",) if config.generator.enforce_eager else ()
    ) + (
        ("--enable-prefix-caching",)
        if config.generator.enable_prefix_caching
        else ("--disable-prefix-caching",)
    ) + (
        ("--async-scheduling",)
        if config.generator.async_scheduling
        else ("--no-async-scheduling",)
    ) + (
        ("--max-num-batched-tokens", str(config.generator.max_num_batched_tokens))
        if config.generator.max_num_batched_tokens is not None
        else ()
    ) + (
        ("--enable-sleep-mode",) if config.generator.enable_sleep_mode else ()
    ) + (
        ("--sleep-mode-offload-cudagraph",)
        if config.generator.sleep_mode_offload_cudagraph
        else ()
    ) + (
        # Derived from the single algorithm-owned switch; there is no second
        # public engine flag that could disagree with it. Root validation
        # pairs this with generator.enable_prefix_caching=True, which vLLM
        # requires for routed-expert capture.
        ("--enable-return-routed-experts",)
        if config.algorithm.expert_replay.enabled
        else ()
    )
    if config.weights.verification_mode == "sampled":
        module = "titaninfra.rl.backends.vllm.digest_extension"
        command += (
            "--worker-extension-cls",
            f"{module}.DigestWorker",
            "--middleware",
            f"{module}.digest_middleware",
        )
    env = (("VLLM_SERVER_DEV_MODE", "1"),) + (
        (_NCCL_MULTI_RANK_GPU_ENV,) if config.resources.colocate_generators else ()
    )
    if config.model.family == "inkling2_loop":
        env += (("VLLM_PLUGINS", "inkling2_rl"), ("TITANINFRA_INKLING2_RL", "1"))
    return command, port, env


# ---------------------------------------------------------------------------
# Real spawn helpers (lazy heavy imports)
# ---------------------------------------------------------------------------


def _default_spawn_rollout_mesh(num_workers: int) -> Any:
    from torchtitan.rl.actors.monarch.provisioning import spawn_cpu_procs

    return spawn_cpu_procs(num_workers)


def _make_default_spawn_gpu_meshes(
    trainer_gpus: int,
    generator_gpus: int,
    *,
    colocate_generators: bool = False,
) -> Callable[[list[str]], tuple[Any, list[Any]]]:
    """Build the real GPU-mesh spawn for the given role sizes.

    Mirrors upstream ``spawn_proc_mesh``'s single-node path (same
    provisioner, bootstrap helpers and bootstrap command), but the device
    list comes from :func:`plan_device_ids` instead of the launch
    environment, so a recipe can pin the run off GPU 0. Every role's
    bootstrap env is merged through :func:`_merge_role_bootstrap_env`, so a
    co-located run adds the experimental ``NCCL_MULTI_RANK_GPU_ENABLE=1``
    switch to the trainer and every generator mesh uniformly (see there for
    the safety contract).
    """

    def spawn(device_ids: list[str]) -> tuple[Any, list[Any]]:
        from monarch.actor import default_bootstrap_cmd, this_host
        from torchtitan.rl.actors.monarch.provisioning import (
            PerHostProvisioner,
            _bootstrap_generator,
            _preimport_torch,
        )

        trainer_ids, generator_ids = plan_role_device_ids(
            device_ids,
            trainer_gpus,
            generator_gpus,
            colocate_generators=colocate_generators,
        )
        host_mesh = this_host()
        trainer_provisioner = PerHostProvisioner(trainer_ids)
        trainer_mesh = host_mesh.spawn_procs(
            per_host={"gpus": trainer_gpus},
            bootstrap=_preimport_torch,
            bootstrap_command=default_bootstrap_cmd().with_env(
                _merge_role_bootstrap_env(
                    trainer_provisioner.allocate(trainer_gpus),
                    colocate_generators=colocate_generators,
                )
            ),
        )
        generator_meshes = [
            host_mesh.spawn_procs(
                per_host={"gpus": 1},
                bootstrap=_bootstrap_generator,
                bootstrap_command=default_bootstrap_cmd().with_env(
                    _merge_role_bootstrap_env(
                        PerHostProvisioner([device_id]).allocate(1),
                        colocate_generators=colocate_generators,
                    )
                ),
            )
            for device_id in generator_ids
        ]
        return trainer_mesh, generator_meshes

    return spawn


async def _default_setup_elastic_env(mesh: Any) -> None:
    from torchtitan.rl.actors.monarch.torch_elastic import setup_torch_elastic_env

    await setup_torch_elastic_env(mesh)


# ---------------------------------------------------------------------------
# SyncController service adapters (actor endpoint -> service seam)
# ---------------------------------------------------------------------------
#
# Monarch endpoint semantics (verified against monarch/_src/actor/endpoint.py
# and torchtitan's controller): ``endpoint.call(...)`` fans out to EVERY actor
# in the mesh and awaits to a ``ValueMesh`` — never a bare value, even for a
# single-actor mesh. ``endpoint.call_one(...)`` addresses exactly one actor
# and awaits to the bare result; upstream uses it on a rank-0 slice
# (``actor.flatten("rank").slice(rank=0)``) when placement must be
# deterministic. The trainer keeps the ``.call`` fan-out (every rank runs the
# FSDP/EP collectives inside ``train``/``publish_weights``) and takes the
# version/receipt/release mapping off rank 0, exactly like torchtitan's
# ``_get_rank_0_value(...).get(0)``. The rollout seam is the multi-rank
# ``RolloutGroupRouter`` (one deterministic rank slice per group), and the
# generator seam addresses a deterministic rank-0 slice; neither touches a
# ValueMesh on the data plane.


class _TrainerServiceAdapter:
    """``SyncController`` trainer seam over the TrainerActor endpoints.

    The calls fan out to all trainer ranks (collective participation) and
    unwrap rank 0's value from the returned ``ValueMesh``; the all-rank
    metric consistency checks of ``train_with_metrics`` are the exception
    and are documented there.
    """

    def __init__(self, actor: Any) -> None:
        self._actor = actor
        if not hasattr(actor, "train_with_metrics"):
            # Preserve old injected controller fakes; the production actor
            # always exposes the structured endpoint.
            self.train_with_metrics = None

    async def train(self, groups: Any, expected_version: int) -> int:
        result_mesh = await self._actor.train.call(groups, expected_version)
        return result_mesh.get(0)

    async def train_with_metrics(self, groups: Any, expected_version: int) -> Any:
        result_mesh = await self._actor.train_with_metrics.call(groups, expected_version)
        results = list(result_mesh.values())
        if not results:
            raise RuntimeError("trainer train_with_metrics returned no rank results")
        versions = [getattr(result, "policy_version", None) for result in results]
        if any(isinstance(version, bool) or not isinstance(version, int) for version in versions):
            raise TypeError(f"trainer rank policy_version values must be integers, got {versions!r}")
        if len(set(versions)) != 1:
            raise RuntimeError(
                f"trainer ranks returned inconsistent policy_version values: {versions!r}"
            )
        rank_metrics = [getattr(result, "metrics", None) for result in results]
        if any(not isinstance(metrics, Mapping) for metrics in rank_metrics):
            raise TypeError(
                "every trainer rank must return a metrics mapping, got "
                f"{[type(metrics).__name__ for metrics in rank_metrics]}"
            )
        from titaninfra.rl.services.trainer import TrainStepResult

        return TrainStepResult(
            policy_version=versions[0],
            metrics=combine_rank_metrics(rank_metrics),
        )

    async def publish_weights(self, version: int) -> Any:
        receipt_mesh = await self._actor.publish_weights.call(version)
        return receipt_mesh.get(0)

    async def save_checkpoint(self, state: Any, *, optimizer_updated: bool, force: bool = False) -> None:
        if force:
            state = {**state, "_force_checkpoint": True}
        result_mesh = await self._actor.save_checkpoint.call(
            state, optimizer_updated=optimizer_updated
        )
        return result_mesh.get(0)

    async def resume_state(self) -> Any:
        result_mesh = await self._actor.resume_state.call()
        return result_mesh.get(0)

    async def release_unused_memory(self) -> Mapping[str, int | float]:
        """Release unused CUDA allocator cache on every trainer rank (the
        co-located train -> vLLM-wake window). Monarch ``.call`` resolves only
        once all ranks answered, so awaiting the mesh waits for every rank;
        rank 0's mapping is returned verbatim, like ``resume_state``.
        """
        result_mesh = await self._actor.release_unused_memory.call()
        return result_mesh.get(0)


class _GeneratorServiceAdapter:
    """Controller seam over one generator or a synchronous replica pool."""

    def __init__(self, actor: Any) -> None:
        from titaninfra.rl.services.generator_pool import GeneratorPool

        self._pool = GeneratorPool.from_actors(actor)

    @property
    def num_generators(self) -> int:
        return self._pool.num_generators

    async def pause(self, mode: str = "abort", *, clear_cache: bool = True) -> None:
        return await self._pool.pause(mode, clear_cache=clear_cache)

    async def hibernate(self) -> None:
        return await self._pool.hibernate()

    async def wake_for_publish(self) -> None:
        return await self._pool.wake_for_publish()

    async def complete_wakeup(self) -> None:
        return await self._pool.complete_wakeup()

    async def verify_and_resume(self, version: int, receipt: Any) -> Any:
        return await self._pool.verify_and_resume(version, receipt)

    async def restore(self, version: int, receipt: Any) -> Any:
        return await self._pool.restore(version, receipt)

    async def probe(self, version: int) -> Any:
        return await self._pool.probe(version)


# ---------------------------------------------------------------------------
# Private event loop thread
# ---------------------------------------------------------------------------


class _LoopThread:
    """A daemon thread running one event loop for the runtime's lifetime."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="titaninfra-rl-runtime-loop",
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(timeout=30):
            raise RuntimeError("runtime event loop thread failed to start")

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self._ready.set()
        self.loop.run_forever()

    def submit(self, coro: Awaitable[Any]) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=30)


# ---------------------------------------------------------------------------
# MonarchRuntime
# ---------------------------------------------------------------------------


class MonarchRuntime:
    """Synchronous runtime seam: meshes, thin actors, SyncController, one loop.

    Construction provisions eagerly (mesh spawns, elastic env, actor spawns,
    controller), bounded by ``resources.startup_timeout_seconds``: on timeout
    the pending ``_start`` is cancelled, the partial provisioning is torn down
    with the shutdown budget, and a ``RuntimeError`` names the wedged phase
    and the budget. :meth:`run_step` is a synchronous bridge onto the
    runtime's single private event loop (a dedicated thread, unless an
    external loop is injected); calls are strictly serialized and the
    controller's result or exception passes through unchanged.
    :meth:`run_rollout_test` is the same bridge onto the controller's
    frozen-policy ``freeze_step`` (rollout and classification only, never the
    optimizer or the weight-swap path), sharing the ``_step_lock``
    serialization. :meth:`close` is synchronous and idempotent, bounded by
    ``resources.shutdown_timeout_seconds``: drain the actors (consumers
    first: rollout, environment, generator, trainer — the environment actor
    closes before the generators so no new session can race its
    ``close_all_sessions`` sweep), then — in ``finally``, so a wedged
    actor close cannot skip it — stop every mesh through :func:`stop_meshes`
    with per-mesh error isolation, and stop only the loop the runtime owns.
    One overall budget covers the whole teardown (never a per-actor/per-mesh
    timeout); a wedged close or stop is cancelled at the deadline, recorded,
    and never prevents the remaining cleanup. Teardown errors are logged,
    never raised.

    Keyword-only seams (``device_ids``, ``spawn_rollout_mesh``,
    ``spawn_env_mesh``, ``spawn_gpu_meshes``, ``setup_elastic_env``,
    ``controller_factory``, ``loop``) are internal test hooks, not a user
    plugin API. ``device_ids`` overrides the recipe's
    ``resources.device_ids``; when both are unset the plan is the zero-based
    range. ``spawn_env_mesh`` is consulted only for an
    :class:`~titaninfra.rl.config.ActorEnvironmentConfig` recipe: the
    environment actor runs on its own CPU mesh sized by the config's
    ``workers``, spawned before the rollout actor that holds its handle; the
    same count is passed to that actor as ``environment_workers``. An inline
    recipe spawns no env mesh and passes neither the handle nor a count.
    """

    def __init__(
        self,
        config: RLConfig,
        hf_ckpt_path: str | None = None,
        *,
        device_ids: Sequence[str] | None = None,
        spawn_rollout_mesh: Callable[[int], Any] | None = None,
        spawn_env_mesh: Callable[[int], Any] | None = None,
        spawn_gpu_meshes: Callable[[list[str]], tuple[Any, list[Any]]] | None = None,
        setup_elastic_env: Callable[[Any], Awaitable[None]] | None = None,
        controller_factory: Callable[[Any, Any, Any, Any], Any] | None = None,
        loop: Any | None = None,
        run_identity: RunIdentity | None = None,
    ) -> None:
        if not isinstance(config, RLConfig):
            raise TypeError(f"MonarchRuntime expects an RLConfig recipe, got {type(config).__name__}")
        if hf_ckpt_path is not None and not isinstance(hf_ckpt_path, str):
            raise TypeError(f"hf_ckpt_path must be a string or None, got {hf_ckpt_path!r}")
        if run_identity is not None and not isinstance(run_identity, RunIdentity):
            raise TypeError("run_identity must be a RunIdentity or None")
        self._run_identity = run_identity
        self._config = config
        self._hf_ckpt_path = hf_ckpt_path
        # Explicit device plan: the keyword seam wins over the recipe's
        # ``resources.device_ids`` (None at both layers keeps automatic
        # zero-based planning).
        if device_ids is not None:
            self._explicit_device_ids: list[str] | None = list(device_ids)
        elif config.resources.device_ids is not None:
            self._explicit_device_ids = list(config.resources.device_ids)
        else:
            self._explicit_device_ids = None
        self._spawn_rollout_mesh = spawn_rollout_mesh
        self._spawn_env_mesh = spawn_env_mesh
        self._spawn_gpu_meshes = spawn_gpu_meshes
        self._setup_elastic_env = setup_elastic_env
        self._controller_factory = controller_factory

        self._closed = False
        self._step_lock = asyncio.Lock()
        self._initial_state: dict[str, Any] | None = None
        # Last provisioning phase reached by ``_start``; read by the
        # constructor's timeout path to name the wedge in the RuntimeError.
        self._phase = "queued"
        self._start_future: concurrent.futures.Future[Any] | None = None

        self._rollout_mesh: Any | None = None
        self._environment_mesh: Any | None = None
        self._trainer_mesh: Any | None = None
        self._generator_meshes: list[Any] = []
        self._rollout_actors: list[Any] = []
        self._generator_actors: list[Any] = []
        self._environment_actor: Any | None = None
        self._trainer_actor: Any | None = None
        self._controller: Any | None = None

        if loop is None:
            self._loop_thread: _LoopThread | None = _LoopThread()
            self._loop = self._loop_thread.loop
        else:
            self._loop_thread = None
            self._loop = loop

        try:
            future = self._submit(self._start())
            self._start_future = future
            future.result(timeout=config.resources.startup_timeout_seconds)
        except concurrent.futures.TimeoutError:
            # The pending _start would keep writing state on the loop unless
            # it is cancelled first; _abort_provisioning does that, then tears
            # the partial provisioning down with the shutdown budget.
            self._abort_provisioning()
            raise RuntimeError(
                "MonarchRuntime startup timed out after "
                f"{config.resources.startup_timeout_seconds:g}s "
                f"(phase: {self._phase})"
            ) from None
        except BaseException:
            self._abort_provisioning()
            raise

    # -- synchronous facade -------------------------------------------------

    @property
    def run_identity(self) -> RunIdentity | None:
        return self._run_identity

    @property
    def initial_state(self) -> dict[str, Any]:
        if self._initial_state is None:
            raise RuntimeError("MonarchRuntime has not restored its initial state")
        return dict(self._initial_state)

    def run_step(self, samples: Sequence[Sample], *, force_checkpoint: bool = False) -> Any:
        """Run one synchronous controller step on the runtime's event loop.

        When ``config.diagnostics.needs_rollout_groups`` is set, the controller
        also attaches the raw resolved rollout groups to the result; the
        lightweight metrics dict is filled either way once groups resolve.
        """
        if self._closed:
            raise RuntimeError("MonarchRuntime is closed; run_step is refused")
        if isinstance(self._config.schedule, PipelinedConfig):
            raise ControllerStateError(_PIPELINE_SYNC_API_REFUSAL)
        return self._submit(self._run_step_async(samples, force_checkpoint=force_checkpoint)).result()

    def _async_controller(self) -> AsyncController:
        if self._closed or not isinstance(self._config.schedule, AsyncConfig):
            raise ControllerStateError("requires an open AsyncConfig runtime")
        return self._controller

    def submit_step(self, samples: Sequence[Sample]) -> int:
        controller = self._async_controller()
        return self._submit(
            controller.submit_step(samples, include_groups=self._config.diagnostics.needs_rollout_groups)
        ).result()

    def commit_next(self, *, force_checkpoint: bool = False, timeout: float | None = None) -> Any:
        options = {"force_checkpoint": True} if force_checkpoint else {}
        return self._submit(self._async_controller().commit_next(timeout=timeout, **options)).result()

    @property
    def in_flight_count(self) -> int:
        return self._async_controller().in_flight_count

    def aclose(self) -> None:
        if self._controller is None:
            return
        controller = self._async_controller()
        self._controller = None
        budget = self._config.resources.shutdown_timeout_seconds
        self._submit(controller.aclose(budget)).result(timeout=budget)

    def prepare_step(self, samples: Sequence[Sample]) -> Any:
        """Start one pipelined prepare on the runtime's event loop.

        Returns the ``concurrent.futures.Future`` of the controller's
        ``prepare_step`` coroutine: the caller overlaps it with the previous
        commit's durable wait and awaits it with ``.result()``. This is the
        only non-blocking bridge — the concurrency between this prepare and
        the previous commit's deferred save IS the pipeline — and it is
        refused on a synchronous schedule, where no such operation exists.
        ``include_groups`` is bridged from ``config.diagnostics.needs_rollout_groups``
        exactly like ``run_step``.
        """
        if self._closed:
            raise RuntimeError("MonarchRuntime is closed; prepare_step is refused")
        self._require_pipelined_schedule("prepare_step")
        if self._config.diagnostics.needs_rollout_groups:
            return self._submit(self._controller.prepare_step(samples, include_groups=True))
        # Legacy shape, mirroring ``_run_step_async``: no keyword is forwarded
        # so controller fakes without the opt-in parameter keep working.
        return self._submit(self._controller.prepare_step(samples))

    def commit_prepared(
        self, batch: Any, *, force_checkpoint: bool = False, lookahead_samples: Sequence[Sample] | None = None
    ) -> Any:
        """Commit one prepared batch through the pipelined controller.

        Blocking bridge: returns the controller's ``PipelineCommit`` verbatim.
        ``lookahead_samples`` (age-1 schedules only) is forwarded to the same
        controller object unchanged, so the drained lookahead rides the
        returned commit as ``next_prepared`` and the commit keeps its identity
        for :meth:`wait_checkpoint`. Refused on a synchronous schedule; an
        age-0 pipeline rejects lookahead samples inside the controller, loudly
        and before the transaction.
        """
        if self._closed:
            raise RuntimeError("MonarchRuntime is closed; commit_prepared is refused")
        self._require_pipelined_schedule("commit_prepared")
        options = {"force_checkpoint": True} if force_checkpoint else {}
        if lookahead_samples is None:
            # Legacy shape: no keyword is forwarded so controller fakes
            # without the opt-in parameter keep working unchanged.
            return self._submit(self._controller.commit_prepared(batch, **options)).result()
        return self._submit(
            self._controller.commit_prepared(batch, lookahead_samples=lookahead_samples, **options)
        ).result()

    def wait_checkpoint(self, commit: Any) -> Any:
        """Await one commit's durable checkpoint and return its StepResult.

        Blocking bridge over the controller's ``wait_checkpoint``; ``commit``
        must be the exact ``PipelineCommit`` object ``commit_prepared``
        returned — the controller binds durability to that identity and
        rejects a rebuilt one. Refused on a synchronous schedule.
        """
        if self._closed:
            raise RuntimeError("MonarchRuntime is closed; wait_checkpoint is refused")
        self._require_pipelined_schedule("wait_checkpoint")
        return self._submit(self._controller.wait_checkpoint(commit)).result()

    def _require_pipelined_schedule(self, operation: str) -> None:
        if not isinstance(self._config.schedule, PipelinedConfig):
            raise ControllerStateError(
                f"MonarchRuntime.{operation} is a pipelined-schedule operation; "
                "the synchronous schedule drives run_step/run_rollout_test only"
            )

    async def _run_step_async(self, samples: Sequence[Sample], *, force_checkpoint: bool = False) -> Any:
        options = {"force_checkpoint": True} if force_checkpoint else {}
        async with self._step_lock:
            if self._config.diagnostics.needs_rollout_groups:
                return await self._controller.run_step(samples, include_groups=True, **options)
            # Legacy shape: no keyword is forwarded so existing controller
            # fakes (and any custom controller without the opt-in parameter)
            # keep working unchanged.
            return await self._controller.run_step(samples, **options)

    def run_rollout_test(
        self, samples: Sequence[Sample], *, include_groups: bool = False, request_seed: int | None = None
    ) -> Any:
        """Run one synchronous frozen-policy rollout test on the runtime's loop.

        Serialized with ``run_step`` through the same ``_step_lock``, but the
        controller's ``freeze_step`` runs rollout and classification only:
        no optimizer update and no weight publish. Refused once closed. With
        ``include_groups=True`` the raw resolved groups ride along on the
        result; by default only the lightweight metrics dict is filled.
        """
        if self._closed:
            raise RuntimeError("MonarchRuntime is closed; run_rollout_test is refused")
        return self._submit(
            self._run_rollout_test_async(samples, include_groups=include_groups, request_seed=request_seed)
        ).result()

    async def _run_rollout_test_async(
        self, samples: Sequence[Sample], *, include_groups: bool = False, request_seed: int | None = None
    ) -> Any:
        async with self._step_lock:
            options = {} if request_seed is None else {"request_seed": request_seed}
            if include_groups:
                return await self._controller.freeze_step(samples, include_groups=True, **options)
            # Legacy shape, mirroring ``_run_step_async``.
            return await self._controller.freeze_step(samples, **options)

    def close(self) -> None:
        """Synchronous idempotent teardown bounded by the shutdown budget.

        The whole teardown — the controller close (the pipelined controller
        drains its in-flight prepare/commit/save work first), every actor
        close and every mesh stop — shares one overall
        ``resources.shutdown_timeout_seconds`` budget through a
        single remaining-deadline accounting (never a per-actor timeout).
        ``stop_meshes`` runs in ``finally`` inside the teardown, so a wedged
        controller/actor close is cancelled at the deadline, recorded, and
        never prevents the remaining actor closes, the mesh stops or the
        loop stop. Teardown errors are logged, never raised.
        """
        if self._closed:
            return
        self._closed = True
        budget = self._config.resources.shutdown_timeout_seconds
        try:
            future = self._submit(self._close_async())
            try:
                future.result(timeout=budget + _TEARDOWN_GRACE_SECONDS)
            except concurrent.futures.TimeoutError:
                future.cancel()
                logger.error(
                    "close exceeded the shutdown budget (%.3fs); continuing with loop stop",
                    budget,
                )
        finally:
            if self._loop_thread is not None:
                self._loop_thread.stop()

    # -- provisioning ---------------------------------------------------------

    def _submit(self, coro: Awaitable[Any]) -> Any:
        # concurrent.futures.Future.result() works identically for the owned
        # loop thread and a caller-owned injected loop.
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    async def _start(self) -> None:
        config = self._config
        resources = config.resources

        required_gpus = (
            max(resources.trainer_gpus, resources.generator_gpus)
            if resources.colocate_generators
            else resources.trainer_gpus + resources.generator_gpus
        )
        planned_ids = plan_device_ids(required_gpus, self._explicit_device_ids)

        spawn_rollout = self._spawn_rollout_mesh or _default_spawn_rollout_mesh
        self._phase = "spawning meshes"
        # One rollout ActorMesh with N procs: the router routes each group to
        # exactly one rank, so the mesh stays a single owned/closed object.
        self._rollout_mesh = spawn_rollout(resources.rollout_workers)
        actor_environment = isinstance(config.environment, ActorEnvironmentConfig)
        if actor_environment:
            # The environment actor runs on its own CPU mesh (sized by the
            # config's ``workers``), spawned before the rollout actor that
            # will hold its handle. Inline mode spawns nothing here.
            spawn_env = self._spawn_env_mesh or _default_spawn_rollout_mesh
            self._environment_mesh = spawn_env(config.environment.workers)

        spawn_gpu = self._spawn_gpu_meshes or _make_default_spawn_gpu_meshes(
            resources.trainer_gpus,
            resources.generator_gpus,
            colocate_generators=resources.colocate_generators,
        )
        self._trainer_mesh, self._generator_meshes = spawn_gpu(planned_ids)

        setup_elastic = self._setup_elastic_env or _default_setup_elastic_env
        self._phase = "setting up elastic env"
        await setup_elastic(self._trainer_mesh)
        for mesh in self._generator_meshes:
            await setup_elastic(mesh)

        from titaninfra.rl.runtime.actors import (
            EnvironmentActor,
            GeneratorActor,
            RolloutWorkerActor,
            TrainerActor,
        )

        self._phase = "spawning actors"
        ckpt_path = _require_ckpt_path(self._hf_ckpt_path)
        identity_kwargs = {"run_identity": self._run_identity} if self._run_identity is not None else {}
        self._trainer_actor = self._trainer_mesh.spawn(
            "trainer", TrainerActor, TrainerServiceFactory(config, ckpt_path, **identity_kwargs)
        )
        for index, mesh in enumerate(self._generator_meshes):
            name = "generator" if len(self._generator_meshes) == 1 else f"generator_{index}"
            command, port, env = _default_generator_server_spec(config, ckpt_path, index)
            factory = GeneratorServiceFactory(
                vllm_config=_replica_generator_config(config, index),
                hf_ckpt_path=ckpt_path,
                model_family=config.model.family,
                renderer_family=_resolve_renderer_family(config),
                weights=config.weights,
                final_version=config.train.steps,
                server_command=command,
                server_port=port,
                server_env=env,
                expert_replay=config.algorithm.expert_replay,
                **({**identity_kwargs, "replica_index": index,
                    "monitor_config": config.train.logging.resources} if identity_kwargs else {}),
            )
            self._generator_actors.append(mesh.spawn(name, GeneratorActor, factory))
        if actor_environment:
            self._environment_actor = self._environment_mesh.spawn(
                "environment", EnvironmentActor, EnvironmentActorFactory(config, **identity_kwargs)
            )
        rollout_spawn_kwargs: dict[str, Any] = {
            "generator": (
                self._generator_actors[0]
                if len(self._generator_actors) == 1
                else self._generator_actors
            ),
        }
        if actor_environment:
            # Monarch ships the handle out-of-band as a remote reference,
            # exactly like the generator handle above. The configured mesh
            # size travels next to it as the explicit lease count; nothing
            # downstream infers it from the handle's shape.
            rollout_spawn_kwargs["environment"] = self._environment_actor
            rollout_spawn_kwargs["environment_workers"] = config.environment.workers
        self._rollout_actors.append(
            self._rollout_mesh.spawn(
                "rollout_worker",
                RolloutWorkerActor,
                RolloutServiceFactory(config, ckpt_path, **identity_kwargs),
                **rollout_spawn_kwargs,
            )
        )

        # Bring the services up before the controller can touch them: engine
        # init is a trainer-mesh-wide collective, and the generator's start
        # brings the vLLM server up and commits the born evidence. Both fan
        # out over ``.call`` (all ranks must run them); a failure here aborts
        # provisioning via the constructor's cleanup path.
        self._phase = "initializing trainer"
        await self._trainer_actor.initialize.call()
        trainer_service = _TrainerServiceAdapter(self._trainer_actor)
        self._phase = "reading trainer resume state"
        resumed = await trainer_service.resume_state()
        if not isinstance(resumed, Mapping):
            raise TypeError(f"trainer resume_state must be a mapping, got {type(resumed).__name__}")
        self._initial_state = dict(resumed)
        ledger_path = getattr(config.environment, 'turn_ledger', None)
        if ledger_path or 'turn_ledger' in resumed:
            from titaninfra.rl.agent.ledger import TurnLedger

            self._initial_state['turn_ledger'] = TurnLedger.resume(ledger_path, resumed).identity
        version = self._initial_state.get("policy_version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"resume policy_version must be a nonnegative integer, got {version!r}")

        self._phase = "starting generators"

        async def start_replica(actor: Any) -> None:
            await actor.start.call()

        starts = [asyncio.create_task(start_replica(actor)) for actor in self._generator_actors]
        try:
            await asyncio.gather(*starts)
        except BaseException:
            for task in starts:
                task.cancel()
            await asyncio.gather(*starts, return_exceptions=True)
            raise

        if version > 0:
            self._phase = "replaying committed weights"
            generator_service = _GeneratorServiceAdapter(self._generator_actors)
            await generator_service.pause(mode="wait", clear_cache=True)
            receipt = await trainer_service.publish_weights(version)
            await generator_service.restore(version, receipt)

        self._phase = "creating controller"
        # Config type selects the controller independently of the physical
        # weight-swap phases. Preserve the legacy sync factory's default.
        pipelined = isinstance(config.schedule, PipelinedConfig)
        controller_factory = self._controller_factory or (
            AsyncController
            if isinstance(config.schedule, AsyncConfig)
            else PipelinedController
            if pipelined
            else SyncController
        )
        controller_kwargs: dict[str, Any] = {"initial_state": dict(self._initial_state)}
        if resources.max_concurrent_rollout_groups > 1:
            controller_kwargs["max_concurrent_rollout_groups"] = (
                resources.max_concurrent_rollout_groups
            )
        if isinstance(config.schedule, AsyncConfig):
            controller_kwargs["config"] = config.schedule
            controller_kwargs["rollout_timeout"] = config.environment.timeout_seconds
        if pipelined:
            controller_kwargs["max_policy_age"] = config.schedule.max_policy_age
        if pipelined or config.physical_schedule is not ScheduleMode.STATIC_DISJOINT:
            controller_kwargs["schedule"] = config.physical_schedule
        from titaninfra.rl.services.rollout_router import RolloutGroupRouter

        self._controller = controller_factory(
            RolloutGroupRouter.from_actor(
                self._rollout_actors[0], resources.rollout_workers
            ),
            trainer_service,
            _GeneratorServiceAdapter(self._generator_actors),
            config.algorithm,
            **controller_kwargs,
        )
        self._phase = "ready"

    def _abort_provisioning(self) -> None:
        """Bounded teardown of a partially provisioned runtime.

        Order: cancel the pending ``_start`` first so a wedged provisioning
        phase stops writing state on the loop; drain the actors with the
        shutdown budget; always attempt the mesh stops (``finally`` inside the
        teardown — mesh ``stop()`` is the owner-cleanup mechanism and must
        fire even when a close wedged); then stop the owned loop.
        """
        start_future = self._start_future
        if start_future is not None and not start_future.done():
            start_future.cancel()
        if self._loop is not None:
            budget = self._config.resources.shutdown_timeout_seconds
            future = self._submit(self._teardown_async(budget))
            try:
                future.result(timeout=budget + _TEARDOWN_GRACE_SECONDS)
            except concurrent.futures.TimeoutError:
                future.cancel()
                logger.error(
                    "abort teardown exceeded the shutdown budget (%.3fs); abandoning",
                    budget,
                )
            except Exception:
                logger.exception("failed to abort partially provisioned runtime")
        if self._loop_thread is not None:
            self._loop_thread.stop()

    async def _teardown_async(self, budget: float) -> None:
        """Bounded teardown shared by ``close()`` and abort.

        ``budget`` is one overall shutdown budget shared by every actor close
        and mesh stop through a single absolute deadline (never an independent
        per-actor/per-mesh timeout, which would multiply the teardown by the
        item count). The controller close runs FIRST — the pipelined
        controller's ``aclose`` cancels/drains in-flight prepare/commit work
        and makes the last deferred save durable within the same budget —
        then the actors, and mesh stops run in ``finally``: a wedged or
        failing controller/actor close is cancelled/recorded at the deadline
        and never prevents them.
        """
        deadline = asyncio.get_running_loop().time() + budget
        meshes = [
            mesh
            for mesh in (
                self._rollout_mesh,
                self._environment_mesh,
                *self._generator_meshes,
                self._trainer_mesh,
            )
            if mesh is not None
        ]
        try:
            await self._close_controller(deadline)
            await self._close_actors(deadline)
        finally:
            failures = await stop_meshes(meshes, deadline=deadline)
            for mesh, exc in failures:
                logger.error("mesh stop failed (isolated): %r: %s", mesh, exc)
            # Let cancellations of abandoned close/stop tasks settle before
            # the loop is stopped behind us.
            await asyncio.sleep(0)

    async def _close_controller(self, deadline: float) -> None:
        """Bounded controller close before any actor teardown.

        The pipelined controller's ``aclose`` gets the remaining share of the
        one shutdown budget (clamped to a small floor so an already-spent
        budget still lets it cancel-and-abandon rather than raise on a
        non-positive timeout); it drains in-flight prepare/commit work and
        awaits the last deferred save before the actors it calls into are
        torn down. Controllers without ``aclose`` (SyncController, legacy
        fakes) skip the phase unchanged. A failing close is logged, never
        raised — the actor and mesh teardown must still run.
        """
        controller = self._controller
        if controller is None:
            return
        aclose = getattr(controller, "aclose", None)
        if not callable(aclose):
            return
        remaining = deadline - asyncio.get_running_loop().time()
        try:
            await aclose(max(remaining, _CONTROLLER_CLOSE_FLOOR_SECONDS))
        except Exception:
            logger.exception("RL controller close failed (isolated; continuing teardown)")

    async def _close_actors(self, deadline: float) -> None:
        """Close every spawned actor, including partially started replicas.

        Consumers first: rollout workers, then the environment actor (so no
        new session can race its ``close_all_sessions`` sweep), then the
        generators, then the trainer. Each close gets the *remaining* budget;
        one that fails or times out is recorded and the remaining actors are
        still attempted.
        """
        actors = [
            actor
            for actor in (
                *self._rollout_actors,
                self._environment_actor,
                *self._generator_actors,
                self._trainer_actor,
            )
            if actor is not None
        ]
        for actor in actors:
            try:
                await _await_with_deadline(actor.close.call(), deadline)
            except asyncio.TimeoutError:
                logger.error(
                    "RL actor close timed out (isolated; continuing teardown): %r", actor
                )
            except Exception:
                logger.exception("RL actor close failed (isolated; continuing teardown)")

    async def _close_async(self) -> None:
        # Consumers first: rollout workers, then the environment actor, then
        # the generator, then the trainer. A failing or wedged actor close is
        # isolated so the remaining teardown always runs.
        await self._teardown_async(self._config.resources.shutdown_timeout_seconds)
        self._controller = None
        self._rollout_actors, self._generator_actors = [], []
        self._environment_actor = None
        self._trainer_actor = None


def build_runtime(config: RLConfig, hf_ckpt_path: str | None = None, **seams: Any) -> MonarchRuntime:
    """Build the real Monarch-backed RL runtime (the facade's default factory)."""
    return MonarchRuntime(config, hf_ckpt_path, **seams)
