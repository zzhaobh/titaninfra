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
import hashlib
import importlib
import json
import logging
import threading
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from pathlib import Path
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
    RendererConfig,
    RLConfig,
    ScheduleMode,
    SyncConfig,
    VLLMConfig,
    _reject_unverified_rl_image_budget,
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
from titaninfra.rl.scheduling.controller import (
    ControllerStateError,
    StepResult,
    SyncController,
    _validate_evaluation_samples,
)
from titaninfra.rl.scheduling.pipelined import PipelinedController
from titaninfra.rl.task_pair import TaskPairBinding, bind_task_pair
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


_MIN_VLLM_READINESS_TIMEOUT_SECONDS = 600.0
"""Floor for the spawned vLLM server readiness budget.

The inner wait never drops below the historical 600-second default, and it
grows with the recipe's own startup budget when that budget is larger (a cold
FlashInfer MoE JIT build on a fresh node needs several minutes before the
server answers its readiness probe).
"""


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

    Independent stops share the original resources.shutdown_timeout_seconds
    deadline. Even an exhausted deadline permits one loop turn to dispatch
    each cleanup request. Monarch tracks idle progress independently.
    """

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


def _bound_checkpoint_step(config: RLConfig, digest: str | None) -> int:
    """Verify the chosen input once on the host, before allocating trainer or serving GPUs."""
    from titaninfra.rl.checkpoint_integrity import (
        CheckpointIntegrityError,
        bound_resume_location,
        copy_bound_checkpoint,
        latest_checkpoint_step,
        preflight_checkpoint,
    )

    train = config.train
    target = Path(train.dump_folder) / train.ckpt_subdir
    source, explicit_step = bound_resume_location(Path(train.resume_from)) if train.resume_from else (target, None)
    in_place = source.resolve() == target.resolve()
    binding = {"task_pair_digest": digest, "hash_workers": config.resources.checkpoint_hash_workers}
    if getattr(config, "mtp", None) is not None:
        from titaninfra.rl.inkling2_draft import draft_recipe_sha256

        binding["draft_recipe_sha256"] = draft_recipe_sha256(config.mtp)
    save_weights = getattr(getattr(train, "logging", None), "save_weights", True)
    if in_place or not save_weights:
        step = preflight_checkpoint(source, require_checkpoint=bool(train.resume_from), step=explicit_step, **binding)
    else:
        step = explicit_step if explicit_step is not None else latest_checkpoint_step(source)
        if step is None:
            raise CheckpointIntegrityError(f"checkpoint root {source} has no checkpoint to resume")
    if step is None:
        return 0
    if train.exclude_from_loading:
        raise CheckpointIntegrityError("train.exclude_from_loading is incompatible with bound checkpoint resume")
    if not save_weights:
        return step
    if in_place:
        newest = latest_checkpoint_step(target)
        if newest != step:
            raise CheckpointIntegrityError(
                f"recovering step-{step} when the root's highest step is {newest} requires a fresh checkpoint root"
            )
    else:
        copy_bound_checkpoint(source, target, step, **binding)
    return step


async def _record_restored_policy(
    root: Path | None,
    state: Mapping[str, Any],
    receipt: Any,
    proof: Any,
    replica_count: int,
    *,
    probe: Callable[[int], Awaitable[Any]],
) -> None:
    """Reconcile a fresh publication with the saved policy before allowing rollouts."""
    version = state["policy_version"]
    replicas = proof.replicas if replica_count > 1 else (proof,)
    previous_digest = state["weight_verification"].get("inventory_sha256")
    if (
        receipt.policy_version != version
        or receipt.weight_version != str(version)
        or receipt.num_generators != replica_count
        or len(replicas) != replica_count
        or not proof.inventory_sha256
        or (previous_digest is not None and previous_digest != proof.inventory_sha256)
    ):
        raise ValueError("restored publication does not match the checkpoint or generator count")
    rows = []
    for index, row in enumerate(replicas):
        if (
            (replica_count > 1 and row.generator_index != index)
            or row.policy_version != version
            or row.weight_version != str(version)
            or row.previous_policy_version != 0
            or row.verification_mode != "full"
            or row.last_full_verified_version != version
            or row.inventory_sha256 != proof.inventory_sha256
            or not row.checksum_count == row.total_tensor_count > 0
            or row.changed + row.unchanged != row.checksum_count
        ):
            raise ValueError(f"restored replica {index} did not verify the complete policy")
        rows.append({
            "generator_index": index,
            "weight_version": row.weight_version,
            "previous_policy_version": row.previous_policy_version,
            "verification_mode": row.verification_mode,
            "checksum_count": row.checksum_count,
            "changed": row.changed,
            "inventory_sha256": row.inventory_sha256,
        })
    # A restored weight inventory alone cannot attest that each fresh
    # serving process can decode with the checkpoint before training resumes.
    response = await probe(version)
    probes = response if isinstance(response, tuple) else (response,)
    if len(probes) != replica_count:
        raise ValueError("missing restored replica probes")
    for row, item in zip(rows, probes, strict=True):
        if (
            item is None
            or item.policy_version != version
            or not item.token_ids
            or not item.request_id.startswith(f"rl-probe-v{version}-")
        ):
            raise ValueError(f"invalid restored probe from replica {row['generator_index']}")
        row["probe"] = {
            "request_id": item.request_id,
            "policy_version": item.policy_version,
            "token_ids": list(item.token_ids),
        }
    if root is not None:
        result = {key: state[key] for key in ("policy_version", "data_cursor", "step_serial")}
        if "task_pair_digest" in state:
            result["task_pair_digest"] = state["task_pair_digest"]
        if isinstance(state.get("weight_receipt"), Mapping) and "draft_export" in state["weight_receipt"]:
            result["draft_export"] = state["weight_receipt"]["draft_export"]
        result.update(
            replicas=rows, channel_workers=receipt.channel_workers, checkpoint_inventory_sha256=previous_digest
        )
        (root / "restored_policy.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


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
    task_binding: TaskPairBinding | None = None
    checkpoint_step: int | None = None
    draft_binding: Any = None

    def __post_init__(self) -> None:
        _require_ckpt_path(self.hf_ckpt_path)

    def build(self) -> Any:
        from titaninfra.rl.services.trainer import TrainerService

        digest = self.task_binding.verify(self.config, self.hf_ckpt_path) if self.task_binding else None
        return TrainerService(
            self.config,
            self.hf_ckpt_path,
            generator_configs=_generator_configs(self.config),
            **({"task_pair_digest": digest} if digest else {}),
            **({"checkpoint_step": self.checkpoint_step} if self.checkpoint_step is not None else {}),
            **({"draft_binding": self.draft_binding} if self.draft_binding is not None else {}),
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
    _reject_unverified_rl_image_budget(config.renderer)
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
    hf_ckpt_path: str,
    *,
    model_family: str,
    renderer_family: str,
    renderer_config: RendererConfig | None = None,
    max_prompt_tokens: int | None = None,
    max_response_tokens: int | None = None,
    max_context_tokens: int | None = None,
) -> Any:
    """Build the explicitly mapped native renderer from the pinned snapshot."""
    from titaninfra.data.sft_utils import load_tokenizer
    from titaninfra.rl.environments.renderer import build_configured_renderer, renderer_for_family

    selected = _validate_renderer_family(model_family, renderer_family)
    if renderer_config is not None and renderer_config.family != selected:
        raise ValueError("configured renderer family differs from the pinned model mapping")
    tokenizer = load_tokenizer(hf_ckpt_path, trust_remote_code=True)
    if renderer_config is None:
        return renderer_for_family(tokenizer, selected)
    return build_configured_renderer(
        tokenizer,
        renderer_config,
        max_prompt_tokens=max_prompt_tokens,
        max_response_tokens=max_response_tokens,
        max_context_tokens=max_context_tokens,
    )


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
    update: dict[str, object] = {"base_url": base_url}
    if config.generator.inkling2_dspark_verify_cap is not None and config.generator.max_num_seqs is None:
        # The service verifies the resolved schedule against the worker's own readback.
        update["max_num_seqs"] = _generator_max_num_seqs(config)
    return config.generator.model_copy(update=update)


def _generator_max_num_seqs(config: RLConfig) -> int:
    replica_count = config.resources.generator_gpus
    max_concurrent = config.resources.max_concurrent_rollouts
    return config.generator.max_num_seqs or (max_concurrent + replica_count - 1) // replica_count


def _generator_configs(config: RLConfig) -> tuple[VLLMConfig, ...]:
    return tuple(
        _replica_generator_config(config, index)
        for index in range(config.resources.generator_gpus)
    )


def _resolve_rubric_callables(config: RLConfig, *, screening_only: bool = False) -> tuple[Any, Any]:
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
        reward = _resolve_trusted_path(rubric.fn, what="rubric.fn")
        if screening_only:
            from titaninfra.rl.prompt_filter import timed_screening_rubric

            reward = timed_screening_rubric(reward)
        return reward, None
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
    task_binding: TaskPairBinding | None = None
    screening_only: bool = False

    def __post_init__(self) -> None:
        _require_ckpt_path(self.hf_ckpt_path)
        _resolve_renderer_family(self.config)

    def build(self, *, generator: Any, environment: Any | None = None) -> Any:
        from titaninfra.rl.services.rollout import RolloutService

        if self.task_binding:
            self.task_binding.verify(self.config, self.hf_ckpt_path)
        environment_config = self.config.environment
        resources = self.config.resources
        # A synchronous Mini math draw has fixed prompt and sibling slots.
        # Rebuild their logical IDs from the committed draw serial, while the
        # generator's run identity continues to scope each transport request.
        stable_math_requests = (
            self.run_identity is not None
            and not self.screening_only
            and self.config.model.name == "inkling2_loop/Mini"
            and self.config.algorithm.name == "grpo"
            and isinstance(self.config.schedule, SyncConfig)
            and resources.global_rollout_pool
            and resources.rollout_workers == 1
            and self.config.generator.seed is not None
            and not isinstance(environment_config, MessageEnvironmentConfig)
            and environment_config.max_turns == 1
            and environment_config.rollout_fn == "examples.rl.math_env:rollout"
            and isinstance(self.config.rubric, FunctionRubricConfig)
            and self.config.rubric.fn == "titaninfra.rl.rubrics.math:boxed_math_reward"
        )
        request_topology = (
            (self.config.algorithm.num_prompts_per_step, resources.rollout_workers)
            if self.task_binding or stable_math_requests
            else None
        )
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
            renderer_config=self.config.renderer,
            max_prompt_tokens=self.config.rollout.max_prompt_tokens,
            max_response_tokens=self.config.rollout.max_response_tokens,
            max_context_tokens=min(
                self.config.train.seq_len, self.config.generator.max_model_len or DEFAULT_SERVER_MAX_MODEL_LEN
            ),
        )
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
                repetition_detection=self.config.rollout.repetition_detection,
                request_topology=request_topology,
                block_metrics=self.config.diagnostics.block_metrics,
                environment_factory=environment_factory,
                group_reward_fn=group_reward_fn,
            )
        if isinstance(environment_config, MessageEnvironmentConfig):
            environment_factory = _resolve_trusted_path(
                environment_config.factory, what="environment.factory"
            )
            reward_fn, group_reward_fn = _resolve_rubric_callables(self.config, screening_only=self.screening_only)
            return RolloutService(
                renderer,
                generator,
                None,
                reward_fn,
                config=environment_config,
                max_concurrent_rollouts=self.config.resources.max_concurrent_rollouts,
                max_prompt_tokens=self.config.rollout.max_prompt_tokens,
                message_mask=self.config.rollout.message_mask,
                repetition_detection=self.config.rollout.repetition_detection,
                request_topology=request_topology,
                block_metrics=self.config.diagnostics.block_metrics,
                environment_factory=environment_factory,
                group_reward_fn=group_reward_fn,
            )
        rollout_fn = _resolve_trusted_path(self.config.environment.rollout_fn, what="environment.rollout_fn")
        reward_fn, group_reward_fn = _resolve_rubric_callables(self.config, screening_only=self.screening_only)
        return RolloutService(
            renderer,
            generator,
            rollout_fn,
            reward_fn,
            config=self.config.environment,
            max_concurrent_rollouts=self.config.resources.max_concurrent_rollouts,
            max_prompt_tokens=self.config.rollout.max_prompt_tokens,
            message_mask=self.config.rollout.message_mask,
            repetition_detection=self.config.rollout.repetition_detection,
            request_topology=request_topology,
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
    task_binding: TaskPairBinding | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.config.environment, ActorEnvironmentConfig):
            raise ValueError(
                "EnvironmentActorFactory requires an ActorEnvironmentConfig "
                f"environment, got {type(self.config.environment).__name__}"
            )

    def build(self) -> Any:
        from titaninfra.rl.services.environment import EnvironmentSessionService

        if self.task_binding:
            self.task_binding.verify(self.config)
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
    task_binding: TaskPairBinding | None = None
    replica_index: int | None = None
    monitor_config: Any = None
    weights: Any = None
    final_version: int | None = None
    readiness_timeout_seconds: float = 600.0
    """Budget for the spawned vLLM server to answer its readiness probe.

    The inner server wait must not expire before the outer runtime
    construction budget (``resources.startup_timeout_seconds``): a cold
    FlashInfer MoE JIT build alone can take minutes, so a shorter inner
    deadline would abort a server that is still legitimately booting. The
    runtime passes its own startup budget here, keeping the two deadlines
    consistent.
    """

    dspark_raw_path: str | None = None
    dspark_source: dict[str, Any] | None = None
    draft_binding: Any = None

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

        if self.task_binding:
            self.task_binding.verify(path=self.hf_ckpt_path)
            expected = _replica_generator_config(self.task_binding.config, self.replica_index or 0)
            if self.vllm_config != expected:
                raise ValueError("generator configuration does not match its task pair")
        renderer = _build_renderer(
            self.hf_ckpt_path,
            model_family=self.model_family,
            renderer_family=self.renderer_family,
        )
        vllm_config = _with_renderer_stop_policy(self.vllm_config, renderer)
        dspark_kwargs = {}
        if vllm_config.inkling2_dspark is not None:
            if self.dspark_raw_path is None or self.dspark_source is None:
                raise ValueError("factory DSpark requires a verified source receipt in generator provisioning")
            dspark_kwargs = {"dspark_raw_path": self.dspark_raw_path, "dspark_source": self.dspark_source}
        elif self.dspark_raw_path is not None or self.dspark_source is not None:
            raise ValueError("factory DSpark provisioning requires generator.inkling2_dspark='factory'")
        server_env = dict(self.server_env)
        if vllm_config.inkling2_dspark is not None:
            from titaninfra.rl.inkling2_draft_publication import ROOT_ENV, WARM_BOOTSTRAP_ENV, WARM_TARGET_PAIR_ENV

            if (vllm_config.inkling2_dspark == "online") != (self.draft_binding is not None):
                raise ValueError("online DSpark requires an attempt-local draft binding")
            # Clear any ambient path for factory-only servers.
            server_env[ROOT_ENV] = str(self.draft_binding.root) if self.draft_binding else ""
            server_env[WARM_BOOTSTRAP_ENV] = (
                getattr(self.draft_binding, "warm_manifest_sha256", None) or ""
            )
            server_env[WARM_TARGET_PAIR_ENV] = (
                self.draft_binding.warm_target_pair_sha256 or ""
                if self.draft_binding is not None and vllm_config.inkling2_joint_verification
                else ""
            )
            if self.draft_binding is not None:
                dspark_kwargs["draft_binding"] = self.draft_binding
        transport_kwargs = {}
        if (identity := self.run_identity) is not None:
            attempt_scope = [identity.run_id, identity.attempt, identity.restart_count, self.replica_index]
            scope = hashlib.sha256(json.dumps(attempt_scope, separators=(",", ":")).encode("utf-8")).hexdigest()
            transport_kwargs["request_namespace"] = f"rl-{scope}"
        service = GeneratorService(
            vllm_config,
            detokenize=renderer.detokenize,
            parse_completion=renderer.parse_completion,
            expert_replay=self.expert_replay,
            weights=self.weights,
            final_version=self.final_version,
            **transport_kwargs,
            **dspark_kwargs,
        )
        server = VLLMServerProcess(
            list(self.server_command),
            port=self.server_port,
            env=server_env,
            readiness_timeout_seconds=self.readiness_timeout_seconds,
        )
        return service, server


def _factory_dspark_inputs(hf_ckpt_path: str) -> tuple[Path, dict[str, Any]]:
    import os

    from titaninfra.recipes.action.assets import read_override
    from titaninfra.rl.backends.vllm.inkling2_dspark import source_receipt

    if read_override(hf_ckpt_path, "inkling2_loop") is not None:
        raise ValueError("factory DSpark does not support Action vocabulary overrides")
    raw_path = os.environ.get("TITANINFRA_INKLING2_RAW")
    if not raw_path or not (Path(raw_path) / "hf_quant_config.json").is_file():
        raise ValueError("factory DSpark requires TITANINFRA_INKLING2_RAW to name the original packed Mini")
    raw = Path(raw_path).resolve(strict=True)
    converted = Path(hf_ckpt_path).resolve(strict=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if (raw / name).read_bytes() != (converted / name).read_bytes():
            raise ValueError(f"factory DSpark raw and rendered Mini tokenizer assets differ: {name}")
    return raw, source_receipt(raw)


def _default_generator_server_spec(
    config: RLConfig,
    hf_ckpt_path: str,
    replica_index: int = 0,
    *,
    factory_draft: tuple[Path, dict[str, Any]] | None = None,
    screening_only: bool = False,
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
    max_num_seqs = _generator_max_num_seqs(config)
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
    model_args = ()
    trust_args = ("--trust-remote-code",)
    startup_env = ()
    dspark_mode = config.generator.inkling2_dspark
    if dspark_mode is not None and config.model.name != "inkling2_loop/Mini":
        raise ValueError("factory DSpark requires the built-in Inkling-2-Mini server")
    if factory_draft is not None and dspark_mode is None:
        raise ValueError("factory DSpark launch receipt requires generator.inkling2_dspark='factory'")
    if config.model.family == "inkling2_loop":
        import os
        from pathlib import Path

        from titaninfra.recipes.action.assets import read_override
        from titaninfra.rl.weights.inkling_hf import CONFIG_ENV, SOURCE_ENV

        override = read_override(hf_ckpt_path, "inkling2_loop")
        if override:
            if dspark_mode is not None:
                raise ValueError("factory DSpark does not support Action vocabulary overrides")
            if (
                override["output"] != 200058
                or override["input"] != 201024
                or override["ids"] != {"<|content_action|>": 200007}
            ):
                raise ValueError("packed Mini vLLM requires the reserved action vocabulary")
            model_dir = Path(hf_ckpt_path).resolve(strict=True)
            config_path = os.environ.get(CONFIG_ENV)
            if not config_path or not (Path(config_path) / "config.json").is_file():
                raise ValueError("native Mini action launch requires its verified vLLM configuration directory")
            hf_ckpt_path = str(model_dir)
            model_args = (
                "--tokenizer", config_path,
                "--hf-config-path", config_path,
                "--generation-config", hf_ckpt_path,
                "--load-format", "safetensors",
                "--dtype", "bfloat16",
            )
            trust_args = ()
            startup_env = ((SOURCE_ENV, hf_ckpt_path),)
        elif dspark_mode is not None:
            from titaninfra.rl.backends.vllm.inkling2_dspark import options

            raw, _ = factory_draft if factory_draft is not None else _factory_dspark_inputs(hf_ckpt_path)
            hf_ckpt_path = str(raw)
            spec = options(raw, verify_cap=generator_config.inkling2_dspark_verify_cap, max_num_seqs=max_num_seqs)
            model_args = ("--dtype", "bfloat16", "--speculative-config", json.dumps(spec))
        else:
            raw = os.getenv("TITANINFRA_INKLING2_RAW")
            if not raw or not (Path(raw) / "hf_quant_config.json").is_file():
                raise ValueError("TITANINFRA_INKLING2_RAW must point to the original packed Mini snapshot")
            hf_ckpt_path = raw
        executable = os.environ.get("TITANINFRA_INKLING2_VLLM", executable)
    command = (
        executable,
        "serve",
        hf_ckpt_path,
        *model_args,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *trust_args,
        "--enable-scale-out",
        "--logprobs-mode",
        "processed_logprobs",
        "--max-model-len",
        str(config.generator.max_model_len or DEFAULT_SERVER_MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-num-seqs",
        str(max_num_seqs),
    ) + (
        () if screening_only else ("--weight-transfer-config", f'{{"backend":"{config.weights.backend}"}}')
    ) + (
        ("--enforce-eager",) if config.generator.enforce_eager else ()
    ) + (
        ("--enable-prefix-caching",)
        if config.generator.enable_prefix_caching
        else ("--disable-prefix-caching",)
    ) + (
        ("--enable-prompt-tokens-details",) if generator_config.inkling2_r3_cache_isolation else ()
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
        # The frozen inference-only weights are not resent, so the server
        # has to be told to keep them.
        ("--sleep-preserve-parameter-names", *config.generator.sleep_preserve_parameter_names)
        if config.generator.sleep_preserve_parameter_names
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
    module = "titaninfra.rl.backends.vllm.digest_extension"
    mode = config.weights.full_checksum_mode
    if config.generator.inkling2_single_decode_split:
        extension = "SingleSplitDSparkWorker" if dspark_mode is not None else "SingleSplitDigestWorker"
        command += ("--worker-extension-cls", f"titaninfra.rl.backends.vllm.inkling2_split_worker.{extension}")
    elif dspark_mode is not None:
        command += ("--worker-extension-cls", "titaninfra.rl.backends.vllm.inkling2_dspark.DSparkDigestWorker")
    elif (
        startup_env
        or config.weights.backend == "nccl"
        or config.weights.verification_mode == "sampled"
        or mode != "stock"
    ):
        command += ("--worker-extension-cls", f"{module}.DigestWorker")
    env = (("VLLM_SERVER_DEV_MODE", "1"),) + (
        (_NCCL_MULTI_RANK_GPU_ENV,) if config.resources.colocate_generators else ()
    )
    if config.weights.verification_mode == "sampled":
        command += ("--middleware", f"{module}.digest_middleware")
    elif mode != "stock":
        from titaninfra.rl.backends.vllm.digest_extension import (
            FULL_CHECKSUM_BUFFER_ENV,
            FULL_CHECKSUM_MODE_ENV,
            FULL_CHECKSUM_REPLICA_ENV,
        )

        command += ("--middleware", f"{module}.full_digest_middleware")
        env += (
            (FULL_CHECKSUM_MODE_ENV, mode),
            (FULL_CHECKSUM_BUFFER_ENV, str(config.weights.full_checksum_buffer_mib or 16)),
            (FULL_CHECKSUM_REPLICA_ENV, str(replica_index)),
        )
    if config.model.family == "inkling2_loop":
        env += (
            ("VLLM_PLUGINS", "inkling2_rl"),
            ("TITANINFRA_INKLING2_RL", "1"),
            ("PYTHONPATH", _inkling2_plugin_pythonpath()),
        )
    return command, port, env + startup_env


def _inkling2_plugin_pythonpath() -> str:
    """Expose the inkling2_rl vLLM entry point on PYTHONPATH without pip install.

    ``VLLM_PLUGINS`` filters importlib entry points in group
    ``vllm.general_plugins``; writing a standard ``.dist-info`` directory into a
    private shim directory on ``PYTHONPATH`` makes ``plugin()`` discoverable in
    every vLLM server process (API server, EngineCore, worker) without touching
    site-packages.
    """
    import os
    import tempfile
    from pathlib import Path

    import titaninfra

    dist_info = (
        Path(tempfile.gettempdir())
        / f"titaninfra_vllm_plugin_shim_{os.getuid()}"
        / "inkling2_rl_titaninfra-0.1.0.dist-info"
    )
    dist_info.mkdir(parents=True, exist_ok=True)
    files = {
        "METADATA": "Metadata-Version: 2.1\nName: titaninfra-inkling2-rl\nVersion: 0.1.0\n",
        "entry_points.txt": (
            "[vllm.general_plugins]\n"
            "inkling2_rl = titaninfra.rl.backends.vllm.inkling2_rl:plugin\n"
        ),
    }
    for name, content in files.items():
        target = dist_info / name
        if not target.is_file() or target.read_text(encoding="utf-8") != content:
            tmp = dist_info / f".{name}.{os.getpid()}.tmp"
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, target)
    pkg_root = Path(titaninfra.__file__).resolve().parent.parent
    entries: list[str] = []
    for item in (
        str(dist_info.parent),
        str(pkg_root),
        *os.environ.get("PYTHONPATH", "").split(os.pathsep),
    ):
        if item and item not in entries:
            entries.append(item)
    return os.pathsep.join(entries)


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
        import os

        from monarch.actor import default_bootstrap_cmd, this_host
        from torchtitan.rl.actors.monarch.provisioning import (
            PerHostProvisioner,
            _preimport_torch,
        )

        from titaninfra.rl.weights.inkling_readback import OPT_IN

        trainer_ids, generator_ids = plan_role_device_ids(
            device_ids,
            trainer_gpus,
            generator_gpus,
            colocate_generators=colocate_generators,
        )
        host_mesh = this_host()
        trainer_provisioner = PerHostProvisioner(trainer_ids)
        trainer_env = _merge_role_bootstrap_env(
            trainer_provisioner.allocate(trainer_gpus),
            colocate_generators=colocate_generators,
        )
        if os.environ.get(OPT_IN) == "1":
            trainer_env[OPT_IN] = "1"
        trainer_mesh = host_mesh.spawn_procs(
            per_host={"gpus": trainer_gpus},
            bootstrap=_preimport_torch,
            bootstrap_command=default_bootstrap_cmd().with_env(trainer_env),
        )
        generator_meshes = list(_spawn_generator_meshes(generator_ids, colocate_generators=colocate_generators))
        return trainer_mesh, generator_meshes

    return spawn


def _spawn_generator_meshes(device_ids: Sequence[str], *, colocate_generators: bool = False) -> Iterable[Any]:
    from monarch.actor import default_bootstrap_cmd, this_host
    from torchtitan.rl.actors.monarch.provisioning import PerHostProvisioner, _bootstrap_generator

    host_mesh = this_host()
    for device_id in device_ids:
        yield host_mesh.spawn_procs(
            per_host={"gpus": 1},
            bootstrap=_bootstrap_generator,
            bootstrap_command=default_bootstrap_cmd().with_env(
                _merge_role_bootstrap_env(
                    PerHostProvisioner([device_id]).allocate(1), colocate_generators=colocate_generators
                )
            ),
        )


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

    Check the returned ``ValueMesh`` against the configured trainer allocation
    before reducing metrics or accepting progress and recovery receipts.
    No second RPC or distributed collective is needed.
    """

    def __init__(self, actor: Any, *, trainer_ranks: int) -> None:
        if type(trainer_ranks) is not int or trainer_ranks < 1:
            raise ValueError("trainer_ranks must be a positive integer")
        self._trainer_ranks = trainer_ranks
        self._actor = actor
        if not hasattr(actor, "train_with_metrics"):
            # Preserve old injected controller fakes; the production actor
            # always exposes the structured endpoint.
            self.train_with_metrics = None

    def _rank_results(self, operation: str, mesh: Any) -> list[Any]:
        results = list(mesh.values())
        if len(results) != self._trainer_ranks:
            raise RuntimeError(
                f"trainer {operation} expected {self._trainer_ranks} rank results, got {len(results)}"
            )
        return results

    @staticmethod
    def _agreed_version(versions: list[Any]) -> int:
        if any(isinstance(version, bool) or not isinstance(version, int) for version in versions):
            raise TypeError(f"trainer rank policy_version values must be integers, got {versions!r}")
        if len(set(versions)) != 1:
            raise RuntimeError(
                f"trainer ranks returned inconsistent policy_version values: {versions!r}"
            )
        return versions[0]

    async def train(self, groups: Any, expected_version: int) -> int:
        result_mesh = await self._actor.train.call(groups, expected_version)
        return self._agreed_version(self._rank_results("train", result_mesh))

    async def train_with_metrics(self, groups: Any, expected_version: int) -> Any:
        result_mesh = await self._actor.train_with_metrics.call(groups, expected_version)
        results = self._rank_results("train_with_metrics", result_mesh)
        version = self._agreed_version([getattr(result, "policy_version", None) for result in results])
        rank_metrics = [getattr(result, "metrics", None) for result in results]
        if any(not isinstance(metrics, Mapping) for metrics in rank_metrics):
            raise TypeError(
                "every trainer rank must return a metrics mapping, got "
                f"{[type(metrics).__name__ for metrics in rank_metrics]}"
            )
        from titaninfra.rl.services.trainer import TrainStepResult

        return TrainStepResult(
            policy_version=version,
            metrics=combine_rank_metrics(rank_metrics),
        )

    async def publish_weights(self, version: int) -> Any:
        receipt_mesh = await self._actor.publish_weights.call(version)
        receipts = self._rank_results("publish_weights", receipt_mesh)
        # Timings, ULP samples and draft exports can legitimately vary by rank.
        senders = [getattr(receipt, "sender_rank", None) for receipt in receipts]
        if (
            any(type(rank) is not int for rank in senders)
            or set(senders) != set(range(self._trainer_ranks))
            or receipt_mesh.get(0).sender_rank != 0
        ):
            raise RuntimeError(f"trainer publish_weights returned invalid sender ranks: {senders!r}")
        for receipt in receipts:
            if (
                type(getattr(receipt, "policy_version", None)) is not int
                or receipt.policy_version != version
                or getattr(receipt, "weight_version", None) != str(version)
            ):
                raise RuntimeError(
                    f"trainer publish_weights rank {receipt.sender_rank} did not attest version {version}"
                )
        return receipt_mesh.get(0)

    async def save_checkpoint(self, state: Any, *, optimizer_updated: bool, force: bool = False) -> bool | None:
        if force:
            state = {**state, "_force_checkpoint": True}
        result_mesh = await self._actor.save_checkpoint.call(
            state, optimizer_updated=optimizer_updated
        )
        results = self._rank_results("checkpoint", result_mesh)
        # Older service implementations do not attest to persistence.
        if all(value is None for value in results):
            return None
        if any(type(value) is not bool or value is not results[0] for value in results):
            raise RuntimeError(f"inconsistent trainer checkpoint receipts: {results!r}")
        return results[0]

    async def resume_state(self) -> Any:
        result_mesh = await self._actor.resume_state.call()
        states = self._rank_results("resume_state", result_mesh)
        if any(state != states[0] for state in states[1:]):
            raise RuntimeError("trainer ranks returned inconsistent resume_state records")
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
        screening_only: bool = False,
        screening_root: Path | None = None,
    ) -> None:
        if not isinstance(config, RLConfig):
            raise TypeError(f"MonarchRuntime expects an RLConfig recipe, got {type(config).__name__}")
        _reject_unverified_rl_image_budget(config.renderer)
        if hf_ckpt_path is not None and not isinstance(hf_ckpt_path, str):
            raise TypeError(f"hf_ckpt_path must be a string or None, got {hf_ckpt_path!r}")
        if run_identity is not None and not isinstance(run_identity, RunIdentity):
            raise TypeError("run_identity must be a RunIdentity or None")
        if type(screening_only) is not bool:
            raise TypeError("screening_only must be a Boolean")
        if screening_root is not None and (not screening_only or not isinstance(screening_root, Path)):
            raise ValueError("screening_root requires a Path and a screening-only runtime")
        self._screening_root = screening_root
        if screening_only:
            settings = config.prompt_filter
            if (
                run_identity is not None
                or settings is None
                or not settings.enabled
                or not isinstance(config.schedule, SyncConfig)
                or config.algorithm.name != "grpo"
                or config.environment.max_turns != 1
                or config.resources.colocate_generators
                or not config.resources.global_rollout_pool
                or isinstance(config.environment, ActorEnvironmentConfig)
                or getattr(config.environment, "turn_ledger", None) is not None
                or config.generator.inkling2_dspark not in (None, "factory")
                or spawn_gpu_meshes is not None
                or controller_factory is not None
            ):
                raise ValueError("screening_only requires an unbound synchronous generator-only prompt filter")
        self._screening_only = screening_only
        self._screening_closed_cleanly = False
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
        self._serving_health: asyncio.Task[None] | None = None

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
        if self._screening_only:
            raise ControllerStateError("screening-only runtime cannot train")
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

    def bind_prompt_filter(self, binding: Mapping[str, Any]) -> None:
        """Install a frozen selection on the controller loop before training begins."""
        settings = self._config.prompt_filter
        if self._screening_only or self._closed or settings is None or not settings.enabled:
            raise RuntimeError("prompt filtering requires an active, enabled runtime")

        async def bind():
            async with self._step_lock:
                self._controller.bind_prompt_filter(binding)

        self._submit(bind()).result()

    def run_prompt_screening(self, samples: Sequence[Sample]) -> tuple[StepResult, ...]:
        """Run one bounded window of logical screening batches on the frozen pool."""
        if self._closed:
            raise RuntimeError("MonarchRuntime is closed; run_prompt_screening is refused")
        return self._submit(self._run_prompt_screening_async(samples)).result()

    async def _run_prompt_screening_async(self, samples: Sequence[Sample]) -> tuple[StepResult, ...]:
        async with self._step_lock:
            settings = self._config.prompt_filter
            if (
                not self._screening_only
                or not self._config.resources.global_rollout_pool
                or settings is None
                or not settings.enabled
            ):
                raise ValueError("prompt screening requires a dedicated enabled frozen batch")
            siblings = self._config.algorithm.group_size
            rounds = (settings.samples_per_prompt or siblings) // siblings
            width = settings.resolve_prompts_per_batch(
                authorized_gpu_count=self._config.resources.generator_gpus, group_size=siblings
            )
            window_batches = getattr(settings, "streaming_window_batches", 1)
            if type(window_batches) is not int or window_batches < 1 or (window_batches > 1 and not settings.streaming):
                raise ValueError("multi-batch prompt screening requires enabled streaming")
            window_width = width * window_batches
            count = len(samples)
            if (
                count > settings.sample_count
                or not count
                or count not in (window_width, settings.sample_count % window_width)
            ):
                raise ValueError(
                    "prompt screening requires one complete window or the configured short final batch window"
                )
            seeds = tuple(settings.seed + index for index in range(rounds))
            if window_batches > 1:
                return await self._controller.freeze_screening(samples, request_seeds=seeds, batch_width=width)
            return await self._controller.freeze_screening(samples, request_seeds=seeds)

    def run_rollout_test(
        self,
        samples: Sequence[Sample],
        *,
        include_groups: bool = False,
        request_seed: int | None = None,
        global_evaluation: bool = False,
        prompt_screening: bool = False,
    ) -> Any:
        """Run one synchronous frozen-policy rollout test on the runtime's loop.

        Serialized with ``run_step`` through the same ``_step_lock``, but the
        controller's ``freeze_step`` runs rollout and classification only:
        no optimizer update and no weight publish. Refused once closed. With
        ``include_groups=True`` the raw resolved groups ride along on the
        result; by default only the lightweight metrics dict is filled.
        Global evaluation admits the configured frozen evaluation snapshot in one call.
        """
        if self._closed:
            raise RuntimeError("MonarchRuntime is closed; run_rollout_test is refused")
        if self._screening_only and global_evaluation:
            raise ControllerStateError("screening-only runtime cannot run global evaluation")
        return self._submit(
            self._run_rollout_test_async(
                samples, include_groups=include_groups, request_seed=request_seed,
                global_evaluation=global_evaluation, prompt_screening=prompt_screening,
            )
        ).result()

    async def _run_rollout_test_async(
        self,
        samples: Sequence[Sample],
        *,
        include_groups: bool = False,
        request_seed: int | None = None,
        global_evaluation: bool = False,
        prompt_screening: bool = False,
    ) -> Any:
        async with self._step_lock:
            options = {} if request_seed is None else {"request_seed": request_seed}
            if type(global_evaluation) is not bool:
                raise TypeError("global_evaluation must be a Boolean")
            if type(prompt_screening) is not bool:
                raise TypeError("prompt_screening must be a Boolean")
            if prompt_screening:
                settings = self._config.prompt_filter
                if (
                    not self._screening_only
                    or global_evaluation
                    or not include_groups
                    or not self._config.resources.global_rollout_pool
                    or settings is None
                    or not settings.enabled
                ):
                    raise ValueError("global prompt screening requires a dedicated enabled frozen batch")
                siblings = self._config.algorithm.group_size
                rounds = (settings.samples_per_prompt or siblings) // siblings
                if type(request_seed) is not int or not settings.seed <= request_seed < settings.seed + rounds:
                    raise ValueError("request seed is outside the configured prompt screening rounds")
                width = settings.resolve_prompts_per_batch(
                    authorized_gpu_count=self._config.resources.generator_gpus, group_size=siblings
                )
                count = len(samples)
                if not count or count not in (width, settings.sample_count % width):
                    raise ValueError("prompt screening requires one complete batch or the configured short final batch")
                samples = _validate_evaluation_samples(samples, count)
                options["evaluation_prompts"] = count
            if global_evaluation:
                if not self._config.resources.global_rollout_pool:
                    raise ValueError("global evaluation requires resources.global_rollout_pool")
                evaluation = self._config.evaluation
                if evaluation is None:
                    raise ValueError("global evaluation requires an evaluation config")
                if type(request_seed) is not type(evaluation.seed) or request_seed != evaluation.seed:
                    raise ValueError("global evaluation request seed differs from evaluation.seed")
                samples = _validate_evaluation_samples(samples, evaluation.sample_count)
                options["evaluation_prompts"] = evaluation.sample_count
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
            if self._screening_only and not self._screening_closed_cleanly:
                raise RuntimeError("screening runtime did not confirm GPU teardown")
            return
        self._closed = True
        budget = self._config.resources.shutdown_timeout_seconds
        try:
            future = self._submit(self._close_async())
            try:
                future.result(timeout=budget + _TEARDOWN_GRACE_SECONDS)
            except concurrent.futures.TimeoutError:
                future.cancel()
                if self._screening_only:
                    raise RuntimeError("screening runtime timed out before confirming GPU teardown") from None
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

        required_gpus = resources.generator_gpus
        if not self._screening_only:
            required_gpus = (
                max(resources.trainer_gpus, resources.generator_gpus)
                if resources.colocate_generators
                else resources.trainer_gpus + resources.generator_gpus
            )
        planned_ids = plan_device_ids(required_gpus, self._explicit_device_ids)
        if self._screening_only and (
            len(set(planned_ids)) != required_gpus
            or (self._explicit_device_ids is not None and len(self._explicit_device_ids) != required_gpus)
        ):
            raise ValueError("screening_only requires exactly generator_gpus unique device IDs")

        self._phase = "resolving task identity"
        task_binding = checkpoint_step = None
        if not self._screening_only:
            task_binding = bind_task_pair(
                config, self._hf_ckpt_path or "", self._run_identity.paths.attempt_root if self._run_identity else None
            )
            if task_binding or getattr(config, "mtp", None) is not None:
                checkpoint_step = _bound_checkpoint_step(config, task_binding.digest if task_binding else None)
        factory_draft = None
        draft_binding = None
        dspark_kwargs = {}
        if config.generator.inkling2_dspark is not None:
            self._phase = "verifying factory DSpark source"
            factory_draft = await asyncio.to_thread(_factory_dspark_inputs, _require_ckpt_path(self._hf_ckpt_path))
            raw, source = factory_draft
            dspark_kwargs = {"dspark_raw_path": str(raw), "dspark_source": source}
            if config.generator.inkling2_dspark == "online":
                from titaninfra.rl.inkling2_draft import draft_recipe_sha256
                from titaninfra.rl.inkling2_draft_export import hash_target_snapshot
                from titaninfra.rl.inkling2_draft_publication import DraftBinding

                if self._run_identity is None or Path(config.mtp.raw_model_path).resolve(strict=True) != raw:
                    raise ValueError("online DSpark requires an attempt identity and a shared factory source")
                self._phase = "binding online DSpark to the converted target"
                root = self._run_identity.paths.attempt_root.resolve() / "drafts"
                model_digest = await asyncio.to_thread(hash_target_snapshot, Path(self._hf_ckpt_path))
                draft_binding = DraftBinding(
                    root, model_digest, draft_recipe_sha256(config.mtp),
                    warm_manifest_sha256=config.mtp.warm_start_manifest_sha256,
                    warm_target_pair_sha256=config.generator.inkling2_warm_target_pair_sha256,
                )
                root.mkdir(mode=0o700, exist_ok=False)
                dspark_kwargs["draft_binding"] = draft_binding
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

        if self._screening_only:
            # Keep each handle even if the next replica fails to provision.
            self._generator_meshes.extend(_spawn_generator_meshes(planned_ids))
        else:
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
        if task_binding is not None:
            identity_kwargs["task_binding"] = task_binding
        if not self._screening_only:
            self._trainer_actor = self._trainer_mesh.spawn(
                "trainer", TrainerActor, TrainerServiceFactory(
                    config, ckpt_path, **identity_kwargs,
                    **({"checkpoint_step": checkpoint_step} if checkpoint_step is not None else {}),
                    **({"draft_binding": draft_binding} if draft_binding is not None else {}),
                )
            )
        for index, mesh in enumerate(self._generator_meshes):
            name = "generator" if len(self._generator_meshes) == 1 else f"generator_{index}"
            server_options = {"factory_draft": factory_draft} if factory_draft is not None else {}
            if self._screening_only:
                server_options["screening_only"] = True
            command, port, env = _default_generator_server_spec(config, ckpt_path, index, **server_options)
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
                readiness_timeout_seconds=max(
                    config.resources.startup_timeout_seconds, _MIN_VLLM_READINESS_TIMEOUT_SECONDS
                ),
                expert_replay=config.algorithm.expert_replay,
                **dspark_kwargs,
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
                RolloutServiceFactory(config, ckpt_path, screening_only=self._screening_only, **identity_kwargs),
                **rollout_spawn_kwargs,
            )
        )

        # Bring the services up before the controller can touch them: engine
        # init is a trainer-mesh-wide collective, and the generator's start
        # brings the vLLM server up and commits the born evidence. Both fan
        # out over ``.call`` (all ranks must run them); a failure here aborts
        # provisioning via the constructor's cleanup path.
        trainer_service = None
        if self._screening_only:
            version = 0
            self._initial_state = {
                "policy_version": version,
                "data_cursor": 0,
                "step_serial": 0,
                "totals": {"accepted": 0, "excluded": 0, "pending": 0},
            }
        else:
            self._phase = "initializing trainer"
            await self._trainer_actor.initialize.call()
            trainer_service = _TrainerServiceAdapter(self._trainer_actor, trainer_ranks=resources.trainer_gpus)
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

            if resources.release_trainer_cache_before_generator_start:
                # Initialization includes checkpoint restoration. Only the validated
                # committed policy is live, and no generator has started yet.
                self._phase = "releasing trainer CUDA cache before generator startup"
                await trainer_service.release_unused_memory()

        self._phase = "starting generators"

        bootstrap = None
        if version == 0 and draft_binding is not None and draft_binding.warm_manifest_sha256 is not None:
            bootstrap = draft_binding.bootstrap_export()

        async def start_replica(actor: Any) -> Any:
            if bootstrap is not None:
                return await actor.start.call_one(bootstrap_draft=bootstrap)
            return await actor.start.call()

        starts = [asyncio.create_task(start_replica(actor)) for actor in self._generator_actors]
        try:
            started = await asyncio.gather(*starts)
            if bootstrap is not None:
                draft_binding.validate_bootstrap(bootstrap, started, len(self._generator_actors))
                path = draft_binding.root.parent / "warm-start-v0.json"
                with path.open("x", encoding="utf-8") as stream:
                    json.dump({"policy_version": 0, "replicas": started}, stream, sort_keys=True, allow_nan=False)
                    stream.write("\n")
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
            verification = await generator_service.restore(version, receipt)
            if draft_binding is not None:
                restored = dict(
                    self._initial_state,
                    weight_receipt=dataclasses.asdict(receipt),
                    weight_verification=dataclasses.asdict(verification),
                )
                draft_binding.validate_restored_pair(self._initial_state, restored, len(self._generator_actors))
            if task_binding is not None or draft_binding is not None:
                await _record_restored_policy(
                    self._run_identity.paths.attempt_root if self._run_identity else None,
                    self._initial_state, receipt, verification, len(self._generator_actors),
                    probe=generator_service.probe,
                )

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
        monitor = config.train.logging.resources
        root = self._run_identity.paths.attempt_root if self._run_identity else self._screening_root
        if root is not None and monitor.enabled and monitor.vllm_scrape:
            from titaninfra.rl.backends.vllm.http import UrllibTransport
            from titaninfra.rl.runtime.serving_health import ScreeningProgress, watch_replicas

            servers = _generator_configs(config)
            replicas = [
                (actor, UrllibTransport(generator.base_url, monitor.scrape_timeout_seconds))
                for actor, generator in zip(self._generator_actors, servers, strict=True)
            ]
            # Training workers own their metrics readers. A frozen screening
            # pool has no RunIdentity or worker logs, so the driver samples it.
            options = {}
            name = "serving_health.jsonl"
            if self._screening_only:
                name = "screening_health.jsonl"
                options["progress"] = [
                    ScreeningProgress(server.base_url, max_bytes=monitor.scrape_max_bytes) for server in servers
                ]
            self._serving_health = asyncio.create_task(watch_replicas(
                replicas, root / name,
                interval=monitor.interval_seconds, timeout=monitor.scrape_timeout_seconds,
                **options,
            ))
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
        now = asyncio.get_running_loop().time
        started = now()
        deadline = started + budget
        meshes = {
            id(mesh): (role, mesh)
            for role, mesh in (
                ("rollout", self._rollout_mesh),
                ("environment", self._environment_mesh),
                *((f"generator[{i}]", mesh) for i, mesh in enumerate(self._generator_meshes)),
                ("trainer", self._trainer_mesh),
            )
            if mesh is not None
        }
        health_seconds = controller_seconds = actor_seconds = 0.0
        actor_failures = []
        try:
            if self._serving_health is not None:
                self._serving_health.cancel()
                await asyncio.gather(self._serving_health, return_exceptions=True)
                self._serving_health = None
            health_seconds = now() - started
            controller_started = now()
            await self._close_controller(deadline)
            controller_seconds = now() - controller_started
            actors_started = now()
            actor_failures = await self._close_actors(deadline)
            actor_seconds = now() - actors_started
        finally:
            mesh_started = now()
            remaining = max(0.0, deadline - mesh_started)
            failures = await stop_meshes((mesh for _, mesh in meshes.values()), deadline=deadline)
            mesh_seconds = now() - mesh_started
            for mesh, exc in failures:
                logger.error(
                    "mesh stop failed (isolated): role=%s mesh=%r: %s",
                    meshes[id(mesh)][0],
                    mesh,
                    exc,
                )
            log = logger.warning if failures else logger.info
            log(
                "RL teardown timings: budget_s=%.3f health_s=%.3f controller_s=%.3f actors_s=%.3f "
                "mesh_budget_s=%.3f mesh_s=%.3f mesh_failures=%d",
                budget,
                health_seconds,
                controller_seconds,
                actor_seconds,
                remaining,
                mesh_seconds,
                len(failures),
            )
            # Let cancellations of abandoned close/stop tasks settle before
            # the loop is stopped behind us.
            await asyncio.sleep(0)
        if getattr(self, "_screening_only", False) and (actor_failures or failures):
            raise RuntimeError("screening runtime did not confirm actor shutdown and mesh stop")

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

    async def _close_actors(self, deadline: float) -> list[str]:
        """Close every spawned actor, including partially started replicas.

        Consumers first: rollout workers, then the environment actor (so no
        new session can race its ``close_all_sessions`` sweep), then the
        generators, then the trainer. Each close gets the *remaining* budget;
        one that fails or times out is recorded and the remaining actors are
        still attempted.
        """

        failures = []

        async def close_one(role, actor):
            if actor is None:
                return
            now = asyncio.get_running_loop().time
            started = now()
            try:
                await _await_with_deadline(actor.close.call(), deadline)
            except asyncio.TimeoutError:
                failures.append(role)
                logger.error(
                    "RL actor close timed out (isolated; continuing teardown): role=%s actor=%r",
                    role,
                    actor,
                )
            except Exception:
                failures.append(role)
                logger.exception("RL actor close failed (isolated; continuing teardown): role=%s", role)
            finally:
                logger.info("RL actor close timing: role=%s elapsed_s=%.3f", role, now() - started)

        for i, actor in enumerate(self._rollout_actors):
            await close_one(f"rollout[{i}]", actor)
        await close_one("environment", self._environment_actor)
        # Replicas own separate vLLM servers. Finish the entire generator
        # phase before starting trainer close, but let servers drain together.
        await asyncio.gather(*(close_one(f"generator[{i}]", actor) for i, actor in enumerate(self._generator_actors)))
        await close_one("trainer", self._trainer_actor)
        return failures

    async def _close_async(self) -> None:
        # Consumers first: rollout workers, then the environment actor, then
        # the generator, then the trainer. A failing or wedged actor close is
        # isolated so the remaining teardown always runs.
        await self._teardown_async(self._config.resources.shutdown_timeout_seconds)
        self._controller = None
        self._rollout_actors, self._generator_actors = [], []
        self._environment_actor = None
        self._trainer_actor = None
        if self._screening_only:
            self._screening_closed_cleanly = True


def build_runtime(config: RLConfig, hf_ckpt_path: str | None = None, **seams: Any) -> MonarchRuntime:
    """Build the real Monarch-backed RL runtime (the facade's default factory)."""
    return MonarchRuntime(config, hf_ckpt_path, **seams)
