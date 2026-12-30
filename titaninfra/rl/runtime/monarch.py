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
* environment mesh — one process per CPU worker for actor environments,
  or per dedicated GPU for vector environments. Inline recipes skip it;
* trainer mesh — ``resources.trainer_gpus`` GPU procs;
* generator meshes — one GPU proc per TP1 generator replica.

The recipe selects logical ordinals in the controller's visible allocation.
:func:`resolve_device_ids` maps them once to host IDs for the upstream
:class:`PerHostProvisioner`. The trainer and generator meshes get
the torch-elastic rendezvous env from upstream ``setup_torch_elastic_env``.
The real spawn helpers live in ``torchtitan.rl.actors.monarch.provisioning``
(Config-free parts only) and ``...torch_elastic``; nothing from the TitanRL
controller (``torchtitan.rl.actors.system`` / ``torchtitan.rl.controller`` /
``torchtitan.rl.trainer``) is used — the transaction state machine is
:titaninfra.rl.scheduling.controller.SyncController`, driven through thin endpoint
adapters.

All actors are spawned with picklable factories (see
``titaninfra.rl.runtime.actors``): the multi-rank trainer actor builds its
``RLTrainerService`` per rank, the generator factory builds the
``(GeneratorService, VLLMServerProcess)`` pair on the generator rank (the
server process owns locks and is never shipped across the boundary), the
rollout factory receives the generator actor handle as a spawn keyword, and
for actor and vector environments the environment service resolves its
trusted factory on the environment rank. The rollout factory receives
the environment actor handle and the allocated worker count as spawn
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
import os
import sys
import threading
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict
from urllib.parse import urlsplit

from titaninfra.compile_cache.artifacts import COMPILER_CACHE_OPTIONS, COMPILER_CACHE_PATHS
from titaninfra.compile_cache.observations import LAUNCH_ID_ENV, valid_launch_id
from titaninfra.config import (
    ActorEnvironmentConfig,
    AsyncConfig,
    ColocatedGPUConfig,
    DisjointGPUConfig,
    ExpertReplayConfig,
    FunctionRubricConfig,
    MessageEnvironmentConfig,
    PipelinedConfig,
    RendererConfig,
    RLConfig,
    ScheduleMode,
    SyncConfig,
    VectorEnvironmentConfig,
    VLLMConfig,
    VLLMWeightConfig,
)
from titaninfra.config._decoder import rl_worker
from titaninfra.config._pipeline import validate_rl_mesh
from titaninfra.config._rl_numerics import _MODEL_TEMPLATE_FAMILIES as _MODEL_TEMPLATE_FAMILIES
from titaninfra.config._rl_numerics import (
    ResolvedNumerics,
    resolve_numerics,
)
from titaninfra.config._rl_numerics import (
    resolve_renderer_family as _resolve_renderer_family,
)
from titaninfra.config._rl_numerics import (
    validate_renderer_family as _validate_renderer_family,
)
from titaninfra.config.gpu import (
    is_gpu_uuid,
    plan_device_partition,
    validate_device_ids,
)
from titaninfra.config.gpu import (
    plan_role_device_ids as plan_role_device_ids,
)
from titaninfra.config.gym import normalize_trusted_path
from titaninfra.config.rl import _reject_unverified_rl_image_budget
from titaninfra.config.schedule import resolve_schedule
from titaninfra.config.task_pair import uses_bound_checkpoint
from titaninfra.config.vllm import DEFAULT_SERVER_MAX_MODEL_LEN
from titaninfra.monitoring.lifecycle import RunIdentity
from titaninfra.rl.diagnostics.train_metrics import combine_rank_metrics
from titaninfra.rl.lineage import restored_empty_steps
from titaninfra.rl.rubrics.composed import (
    ComposedRewardFn,
    GroupRewardFn,
    ResolvedGroupTerm,
    ResolvedRewardTerm,
)
from titaninfra.rl.scheduling.async_controller import AsyncController
from titaninfra.rl.scheduling.controller import (
    ControllerStateError,
    SyncController,
    _validate_evaluation_samples,
)
from titaninfra.rl.scheduling.pipelined import PipelinedController
from titaninfra.rl.task_pair import TaskPairBinding, bind_task_pair, dist_muon_binding
from titaninfra.rl.types import Sample
from titaninfra.rl.weights import inkling_base

if TYPE_CHECKING:
    from titaninfra.config import AdamWConfig, DistMuonConfig
    from titaninfra.planning.shapes import ShapeReport
    from titaninfra.rl.inkling2_draft_publication import DraftBinding
    from titaninfra.rl.services.generator_kernels import GeneratorKernelBinding
    from titaninfra.rl.services.group_distribution import PackedGroupDistributor
    from titaninfra.rl.services.group_packing import LocalGroupBatchBuilder
    from titaninfra.rl.services.trainer import RLTrainerService
    from titaninfra.rl.types import RolloutGroup
    from titaninfra.speculative.binding import DraftOptimizerBinding

__all__ = [
    "EnvironmentActorFactory",
    "GeneratorServiceFactory",
    "MonarchRuntime",
    "RolloutServiceFactory",
    "TrainerServiceFactory",
    "build_runtime",
    "plan_device_ids",
    "plan_role_device_ids",
    "resolve_device_ids",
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
    ids = validate_device_ids(device_ids)
    if ids is None:
        return [str(index) for index in range(total_gpus)]
    if len(ids) < total_gpus:
        raise ValueError(f"need {total_gpus} device ids, got {len(ids)}: {device_ids!r}")
    return list(ids[:total_gpus])


def _cuda_device_count() -> int:
    import torch

    return torch.cuda.device_count()


def _visible_devices(mask: str) -> list[str]:
    """Accept complete GPU UUIDs or numeric ordinals, never ambiguous aliases."""
    ids = mask.split(",")
    if all(is_gpu_uuid(item) for item in ids):
        if len({item.lower() for item in ids}) != len(ids):
            raise ValueError("CUDA_VISIBLE_DEVICES contains duplicate GPU UUIDs")
    else:
        try:
            validate_device_ids(ids)
        except ValueError as exc:
            raise ValueError("CUDA_VISIBLE_DEVICES requires unique numeric IDs or full GPU UUIDs") from exc
    return ids


def resolve_device_ids(
    resources: ColocatedGPUConfig | DisjointGPUConfig,
    *,
    check_available: bool = False,
    device_ids: Sequence[str] | None = None,
) -> list[str]:
    """Resolve recipe ordinals against the launch mask, querying CUDA only for a real launch."""
    count = resources.allocated_gpu_count
    chosen = validate_device_ids(device_ids, expected=count)
    configured = validate_device_ids(resources.device_ids, expected=count)
    if chosen is not None and configured is not None and chosen != configured:
        raise ValueError("device_ids must agree with resources.device_ids")
    logical = list(chosen or configured or plan_device_ids(count))
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = _visible_devices(mask) if mask is not None else None
    available = len(visible) if visible is not None else None
    if check_available:
        actual = _cuda_device_count()
        if available is not None and actual != available:
            raise ValueError(f"CUDA_VISIBLE_DEVICES lists {available} GPUs but CUDA reports {actual} visible devices")
        available = actual
    if available is not None and any(int(item) >= available for item in logical):
        raise ValueError(
            f"resources.device_ids={logical} must index the {available} GPUs visible to the controller "
            "(CUDA_VISIBLE_DEVICES)"
        )
    return logical if visible is None else [visible[int(item)] for item in logical]


def _merge_role_bootstrap_env(
    device_mask: Mapping[str, str], *, is_colocated: bool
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
    if is_colocated:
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


class _TeardownDeadlineExpired(asyncio.TimeoutError):
    """The driver exhausted its budget while waiting for an unfinished task."""


def _proc_stop_idle_seconds() -> str:
    # Read only an already loaded runtime. Diagnostics must not start Monarch
    # during abort, or substitute a default for an unobservable configuration.
    if "monarch" in sys.modules or "monarch.config" in sys.modules:
        try:
            config = importlib.import_module("monarch.config")
            return str(config.get_duration("proc_stop_max_idle").total_seconds())
        except Exception:
            pass
    return "unavailable"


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
        raise _TeardownDeadlineExpired("teardown deadline exhausted")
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


def _checkpoint_draft(
    config: RLConfig, *, planned: AdamWConfig | DistMuonConfig | None = None
) -> DraftOptimizerBinding:
    """Pick the exact draft recipe. Normal checkpoint preflight verifies it again before launch."""
    from io import BytesIO

    from titaninfra.rl.checkpoint_integrity import (
        SIDECAR_NAME,
        CheckpointIntegrityError,
        bound_resume_location,
        latest_checkpoint_step,
    )
    from titaninfra.speculative.binding import bind_draft_optimizer
    from titaninfra.utils.checkpoint_hash import read_checkpoint_hash

    train = config.train
    source = Path(train.dump_folder) / train.ckpt_subdir
    root, step = bound_resume_location(Path(train.resume_from)) if train.resume_from else (source, None)
    if step is None:
        step = latest_checkpoint_step(root)
    if step is None:
        return bind_draft_optimizer(config.mtp, train.optimizer, planned=planned)
    sidecar = root / f"step-{step}" / SIDECAR_NAME
    try:
        raw = BytesIO()
        read_checkpoint_hash(sidecar, sink=raw)
        saved = json.loads(raw.getvalue())["inkling2_mtp"]["recipe_sha256"]
        if not isinstance(saved, str):
            raise ValueError("Missing draft recipe")
        return bind_draft_optimizer(config.mtp, train.optimizer, saved=saved, planned=planned)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise CheckpointIntegrityError(f"Invalid draft recipe at {sidecar}") from exc


def _bound_checkpoint_step(
    config: RLConfig, digest: str | None, *, draft: DraftOptimizerBinding | None = None
) -> int:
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
    binding = {
        "task_pair_digest": digest,
        "hash_workers": config.resources.checkpoint_hash_workers,
        "prefetch_depth": getattr(config.resources, "checkpoint_prefetch_depth", 0),
    }
    binding.update(dist_muon_binding(config))
    if getattr(config, "mtp", None) is not None and config.mtp.detached:
        binding["draft_recipe_sha256"] = (draft or _checkpoint_draft(config)).recipe_sha256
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


class _ActorIdentity(TypedDict, total=False):
    run_identity: RunIdentity
    task_binding: TaskPairBinding


@dataclasses.dataclass(frozen=True, slots=True)
class TrainerServiceFactory:
    """Picklable spawn argument of the multi-rank ``TrainerActor``.

    Carries only the frozen recipe and the pinned HF snapshot path; every
    trainer rank unpickles it and builds its own ``RLTrainerService`` via
    :meth:`build` (nothing initialized crosses the process boundary).
    """

    config: RLConfig
    hf_ckpt_path: str
    run_identity: RunIdentity | None = None
    task_binding: TaskPairBinding | None = None
    checkpoint_step: int | None = None
    draft_binding: Any = None
    trainer_device_ids: tuple[str, ...] | None = None
    planned_shapes: ShapeReport | None = None
    draft_optimizer: DraftOptimizerBinding | None = None

    def __post_init__(self) -> None:
        _require_ckpt_path(self.hf_ckpt_path)

    def build(self) -> RLTrainerService:
        from titaninfra.rl.services.trainer import RLTrainerService

        digest = self.task_binding.verify(self.config, self.hf_ckpt_path) if self.task_binding else None
        return RLTrainerService(
            self.config,
            self.hf_ckpt_path,
            generator_configs=_generator_configs(self.config),
            trainer_device_ids=self.trainer_device_ids,
            **({"planned_shapes": self.planned_shapes} if self.planned_shapes is not None else {}),
            **({"task_pair_digest": digest} if digest else {}),
            **({"checkpoint_step": self.checkpoint_step} if self.checkpoint_step is not None else {}),
            **({"draft_optimizer": self.draft_optimizer} if self.draft_optimizer is not None else {}),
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


def _qwen3_chat_renderer(hf_ckpt_path: str) -> Any:
    """Bind both actors to the same local Qwen/Qwen3-0.6B chat assets."""
    from titaninfra.data.sft_utils import load_tokenizer
    from titaninfra.rl.backends.qwen3_weights import validate_qwen3_checkpoint
    from titaninfra.rl.environments.renderer import renderer_for_family

    root = Path(hf_ckpt_path)
    config = validate_qwen3_checkpoint(root)
    tokenizer = load_tokenizer(hf_ckpt_path, local_files_only=True, trust_remote_code=False)
    # Pin the actual selected template, including any external chat_template.jinja.
    template = tokenizer.chat_template
    if not isinstance(template, str) or hashlib.sha256(template.encode()).hexdigest() != (
        "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
    ):
        raise ValueError("Expected the Qwen3-0.6B chat template")
    renderer = renderer_for_family(tokenizer, "qwen3")
    generation = json.loads((root / "generation_config.json").read_bytes())
    if (
        renderer.stop_token_ids != (151645, 151643)
        or tokenizer.eos_token_id != config.get("eos_token_id")
        or tokenizer.eos_token_id != renderer.stop_token_ids[0]
        or generation.get("eos_token_id") != list(renderer.stop_token_ids)
    ):
        raise ValueError("Qwen3 renderer and snapshot disagree on stop tokens")
    return renderer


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
    if selected == "qwen3":
        if renderer_config is not None:
            RendererConfig.model_validate(renderer_config)
        return _qwen3_chat_renderer(hf_ckpt_path)
    if selected in ("deepseek_v3", "deepseek_v4", "qwen3_5"):
        from titaninfra.rl.environments.text_renderer import build_text_renderer

        if renderer_config is not None:
            RendererConfig.model_validate(renderer_config)
        return build_text_renderer(hf_ckpt_path, selected)
    if selected == "inkling2_loop" and inkling_base.environment():
        inkling_base.verified_assets(hf_ckpt_path)
        tokenizer = load_tokenizer(hf_ckpt_path, local_files_only=True, trust_remote_code=False)
    else:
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
    from titaninfra.rl.numerics import resolve_generator_replica

    return resolve_generator_replica(config, index)


def _generator_configs(config: RLConfig) -> tuple[VLLMConfig, ...]:
    from titaninfra.rl.numerics import verify_worker_numerics

    replicas = tuple(_replica_generator_config(config, index) for index in range(config.resources.generator_gpus))
    verify_worker_numerics(config, replicas)
    return replicas


def _gpu_topology(
    config: RLConfig,
    trainer_ids: list[str],
    generator_ids: list[str],
    servers: tuple[VLLMConfig, ...],
    *,
    environment_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Describe the exact masks and per-replica settings passed to Monarch."""
    result: dict[str, Any] = {
        "trainer_device_ids": trainer_ids,
        "generator_device_ids": generator_ids,
        "allocated_gpu_count": len(set(trainer_ids + generator_ids)),
        "generator_gpus": len(servers),
        "gpu_memory_utilization": [server.gpu_memory_utilization for server in servers],
        "enable_sleep_mode": [server.enable_sleep_mode for server in servers],
    }
    if environment_ids:
        result.update(
            environment_device_ids=environment_ids,
            environment_gpus=len(environment_ids),
            allocated_gpu_count=len(set(trainer_ids + generator_ids + environment_ids)),
        )
    if trainer_ids:
        result.update(
            placement=config.resources.placement,
            trainer_gpus=len(trainer_ids),
            **validate_rl_mesh(config, worker_world_size=len(trainer_ids)),
            sleep_level=servers[0].sleep_level if config.resources.is_colocated else None,
            physical_schedule=config.physical_schedule.value,
            max_policy_age=0 if isinstance(config.schedule, SyncConfig) else config.schedule.max_policy_age,
        )
    return result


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
        reward = _resolve_trusted_path(rubric.fn, what="rubric.fn")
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

    Both CPU and GPU environment actors require the
    ``environment`` keyword — the shared rollout-side session client the
    actor wrapped from the env actor handle — and builds one fresh
    message adapter per sibling. Only the environment worker resolves the
    trusted simulator factory. Vector rollouts use the private session
    score and skip rubric resolution. Inline modes reject a
    non-``None`` ``environment`` as a wiring error.
    """

    config: RLConfig
    hf_ckpt_path: str
    run_identity: RunIdentity | None = None
    task_binding: TaskPairBinding | None = None

    def __post_init__(self) -> None:
        _require_ckpt_path(self.hf_ckpt_path)
        _resolve_renderer_family(self.config)

    def build(self, *, generator: Any, environment: Any | None = None) -> Any:
        from titaninfra.rl.services.rollout import RolloutService

        if self.task_binding:
            self.task_binding.verify(self.config, self.hf_ckpt_path)
        environment_config = self.config.environment
        plan = resolve_schedule(self.config.train, rl=True)
        resources = self.config.resources
        # A refill can vary the width of each draw. Its group positions
        # already include the restored stream cursor, even without a seed.
        # Use the configured logical workers, even if only one group is
        # active. The serving replica is assigned later and can change.
        stable_training_requests = (
            self.run_identity is not None
            and self.config.algorithm.name == "grpo"
            and isinstance(self.config.schedule, SyncConfig)
            and self.config.generator.seed is not None
            and not isinstance(environment_config, MessageEnvironmentConfig)
            and environment_config.max_turns == 1
        )
        # A vector sibling's root ID is both its session key and the prefix
        # for per-turn sampling seeds. Recreate it even on a fresh worker.
        vector = isinstance(environment_config, VectorEnvironmentConfig)
        request_topology: tuple[int | None, int] | None = None
        if getattr(self.config.algorithm, "max_candidate_groups", None) is not None or (
            isinstance(self.config.schedule, AsyncConfig) and self.config.schedule.group_mode
        ):
            request_topology = (None, resources.rollout_workers)
        elif self.task_binding or vector or stable_training_requests:
            request_topology = (self.config.algorithm.num_prompts_per_step, resources.rollout_workers)
        actor_mode = vector or isinstance(environment_config, ActorEnvironmentConfig)
        if actor_mode and environment is None:
            raise ValueError(
                "actor environment mode requires the environment actor handle "
                "(pass environment=<actor mesh> at spawn time)"
            )
        if not actor_mode and environment is not None:
            raise ValueError(
                "an inline environment does not accept the environment actor "
                "handle; use ActorEnvironmentConfig or VectorEnvironmentConfig"
            )
        if vector and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("vector rollout workers require an empty CUDA_VISIBLE_DEVICES mask")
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
        if environment is not None:
            from titaninfra.rl.environments.actor import ActorMessageEnv, VectorActorMessageEnv

            def environment_factory() -> Any:
                # One adapter per sibling. The client pins each session to its worker.
                if vector:
                    return VectorActorMessageEnv(
                        environment, shutdown_timeout_seconds=resources.shutdown_timeout_seconds
                    )
                return ActorMessageEnv(environment)

            if vector:
                reward_fn = group_reward_fn = None
            else:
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
                block_metrics=plan.rl.block_metrics,
                log_sessions=plan.enabled,
                environment_factory=environment_factory,
                group_reward_fn=group_reward_fn,
            )
        if isinstance(environment_config, MessageEnvironmentConfig):
            if (
                self.config.model.name == "inkling2_loop/Mini"
                and self.config.generator.image_inputs
                and inkling_base.environment()
            ):
                fixed = inkling_base.verified_fixed_actions(self.hf_ckpt_path)
                if fixed is not None:
                    from monarch.actor import current_rank

                    if self.task_binding is None:
                        raise ValueError("Fixed Mini Base actions require an explicit task-pair identity")
                    generator = fixed.build(
                        self.config,
                        renderer,
                        receipt_sha256=inkling_base.verified_receipt_sha256(self.hf_ckpt_path),
                        worker_index=current_rank().rank,
                    )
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
                repetition_detection=self.config.rollout.repetition_detection,
                request_topology=request_topology,
                block_metrics=plan.rl.block_metrics,
                log_sessions=plan.enabled,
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
            repetition_detection=self.config.rollout.repetition_detection,
            request_topology=request_topology,
            block_metrics=plan.rl.block_metrics,
            log_sessions=plan.enabled,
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
        return EnvironmentSessionService(factory, log_sessions=resolve_schedule(self.config.train, rl=True).enabled)


def _cuda_device_uuid(index: int) -> str:
    """Normalize CUDA UUIDs from the controller and its worker processes."""
    import uuid

    import torch

    value = getattr(torch.cuda.get_device_properties(index), "uuid", None)
    try:
        identifier = uuid.UUID(str(value).removeprefix("GPU-"))
    except ValueError as error:
        raise RuntimeError(f"CUDA device {index} has no verifiable GPU UUID") from error
    if not identifier.int:
        raise RuntimeError(f"CUDA device {index} has a null GPU UUID")
    return str(identifier)


def _allocation_uuids(device_ids: Sequence[str]) -> dict[str, str]:
    """Capture physical identities before any role is spawned, in the controller's ordinal space."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = _visible_devices(mask) if mask is not None else None
    result = {}
    for device_id in device_ids:
        index = visible.index(device_id) if visible is not None else int(device_id)
        observed = _cuda_device_uuid(index)
        if device_id.startswith("GPU-") and device_id[4:].lower() != observed:
            raise RuntimeError(f"CUDA_VISIBLE_DEVICES disagrees with the UUID at visible index {index}")
        if observed in result.values():
            raise RuntimeError("RL device allocation contains duplicate physical GPU UUIDs")
        result[device_id] = observed
    return result


@dataclasses.dataclass(slots=True)
class _VectorEnvironmentActorFactory:
    """Build the simulator only after checking this rank's dedicated device."""

    config: RLConfig
    device_ids: tuple[str, ...]
    device_uuids: tuple[str, ...]
    run_identity: RunIdentity | None = None
    device_binding: dict[str, Any] | None = dataclasses.field(init=False, default=None)

    def build(self) -> Any:
        from monarch.actor import current_rank

        environment = self.config.environment
        resources = self.config.resources
        rank = current_rank().rank
        if (
            not isinstance(environment, VectorEnvironmentConfig)
            or not isinstance(resources, DisjointGPUConfig)
            or resources.environment_gpus != len(self.device_ids)
            or len(self.device_uuids) != len(self.device_ids)
            or type(rank) is not int
            or not 0 <= rank < len(self.device_ids)
        ):
            raise ValueError("vector environment rank does not match the dedicated GPU allocation")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != ",".join(self.device_ids):
            raise RuntimeError("vector environment process inherited a different GPU mask")

        # Each process exclusively hosts one environment actor. Narrow the
        # mesh mask before CUDA initialization so the engine thread and any
        # SDK it imports also see just the assigned GPU as cuda:0.
        device_id = self.device_ids[rank]
        os.environ["CUDA_VISIBLE_DEVICES"] = device_id
        import torch

        if torch.cuda.is_initialized() and len(self.device_ids) > 1:
            raise RuntimeError("vector environment initialized CUDA before binding its assigned GPU")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("vector environment worker must see exactly one GPU")
        torch.cuda.set_device(0)
        observed = _cuda_device_uuid(0)
        if torch.cuda.current_device() != 0 or observed != self.device_uuids[rank]:
            raise RuntimeError(f"vector environment rank {rank} did not bind the assigned GPU UUID")

        from titaninfra.rl.services.vector import VectorEnvironmentService

        if not isinstance(environment.factory, str):
            raise ValueError("vector environment.factory must be a serialized trusted path")
        factory = _resolve_trusted_path(environment.factory, what="environment.factory")
        capacity = environment.num_envs_per_worker
        service = VectorEnvironmentService.from_factory(
            factory,
            device="cuda:0",
            capacity=capacity,
            batch_wait_seconds=environment.batch_wait_seconds,
            # Ready siblings can outnumber the active simulator slots. Bound
            # waiting starts by rollout fan-out, independent of slot count.
            max_waiting=resources.max_concurrent_rollout_groups * resources.max_concurrent_rollouts,
        )
        self.device_binding = {
            "rank": rank,
            "pid": os.getpid(),
            "device_id": device_id,
            "device": "cuda:0",
            "gpu_uuid": observed,
            "capacity": capacity,
        }
        return service

    async def verify_workers(self, actor: Any) -> list[dict[str, Any]]:
        """Await every actor constructor before allowing the first rollout."""
        environment = self.config.environment
        if not isinstance(environment, VectorEnvironmentConfig):
            raise ValueError("only vector environments report GPU bindings")
        replies = await actor.device_binding.call()
        if len(list(replies.values())) != len(self.device_ids):
            raise RuntimeError("vector environment worker count differs from the GPU allocation")
        workers = []
        pids = set()
        for rank, device_id in enumerate(self.device_ids):
            row = replies.get(rank)
            if (
                not isinstance(row, dict)
                or type(row.get("rank")) is not int
                or row["rank"] != rank
                or row.get("device_id") != device_id
                or row.get("device") != "cuda:0"
                or row.get("gpu_uuid") != self.device_uuids[rank]
                or type(row.get("capacity")) is not int
                or row["capacity"] != environment.num_envs_per_worker
                or type(row.get("pid")) is not int
                or row["pid"] <= 0
                or row["pid"] in pids
            ):
                raise RuntimeError(f"vector environment rank {rank} returned an invalid device binding")
            pids.add(row["pid"])
            workers.append(row)
        return workers


_DIGEST_MODULE = "titaninfra.rl.backends.vllm.digest_extension"


def _worker_extension(
    settings: ResolvedNumerics, weights: VLLMWeightConfig, env: tuple[tuple[str, str], ...]
) -> str | None:
    """Derive the existing serving adapter for this request without loading the worker."""
    if settings.mini_base:
        return inkling_base.WORKER
    dspark = settings.attention.inkling2_dspark
    if settings.attention.inkling2_single_decode_split:
        extension = "SingleSplitDSparkWorker" if dspark is not None else "SingleSplitDigestWorker"
        return f"titaninfra.rl.backends.vllm.inkling2_split_worker.{extension}"
    if dspark is not None:
        return "titaninfra.rl.backends.vllm.inkling2_dspark.DSparkDigestWorker"
    if (
        settings.transfer_backend == "nccl"
        or weights.verification_mode == "sampled"
        or weights.full_checksum_mode != "stock"
    ):
        return f"{_DIGEST_MODULE}.DigestWorker"
    if env:
        from titaninfra.rl.weights.inkling_hf import SOURCE_ENV

        if dict(env).get(SOURCE_ENV):
            return f"{_DIGEST_MODULE}.DigestWorker"
    return None


def _check_launch_option(command: tuple[str, ...], flag: str, expected: str | None) -> None:
    indices = [i for i, part in enumerate(command) if part.partition("=")[0].replace("_", "-") == flag]
    if expected is None and not indices:
        return
    if expected is None or len(indices) != 1 or command[indices[0] : indices[0] + 2] != (flag, expected):
        raise ValueError(f"Generator {flag} differs from the managed launch request")


@dataclasses.dataclass(frozen=True, slots=True)
class _Qwen3GeneratorRequest:
    """Carry only the resolved client and immutable launch expectations across actor spawn."""

    replica: VLLMConfig
    command: tuple[str, ...]
    port: int
    env: tuple[tuple[str, str], ...]
    binding: GeneratorKernelBinding | None


@dataclasses.dataclass(frozen=True, slots=True)
class GeneratorServiceFactory:
    """Picklable spawn argument of the ``GeneratorActor``.

    ``build()`` constructs the ``(GeneratorService, VLLMServerProcess)`` pair
    on the generator rank: the native parser and its stop policy are built from
    the pinned HF snapshot there, and the server process — which owns locks and subprocess
    state — is created here, never shipped across the boundary. The optional
    kernel binding carries the expected decoder depth independently of the
    worker command. The service verifies what the worker actually loaded.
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
    device_id: str | None = None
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
    logging_enabled: bool = True
    kernel_binding: GeneratorKernelBinding | None = None
    qwen3_request: _Qwen3GeneratorRequest | None = None
    numerics: ResolvedNumerics | None = None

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
        self._check_kernel_worker()

    def _check_kernel_worker(self) -> None:
        command = self.server_command
        worker_flags = [s for s in command if s.partition("=")[0] in ("--worker-cls", "--worker_cls")]
        if self.kernel_binding is None:
            if worker_flags:
                raise ValueError("A custom generator kernel worker requires a verifier")
            return
        from titaninfra.rl.backends.vllm.qwen3_swiglu import WORKER_CLS
        from titaninfra.rl.services.generator_kernels import GeneratorKernelBinding

        if (
            type(self.kernel_binding) is not GeneratorKernelBinding
            or self.model_family != "qwen3"
            or worker_flags != ["--worker-cls"]
            or command[-2:] != ("--worker-cls", WORKER_CLS)
        ):
            raise ValueError("Generator kernel verifier requires the managed Qwen3 worker")

    def _check_managed_launch(self) -> None:
        from titaninfra.rl.numerics import verify_generator_sampling

        settings = self.numerics
        if settings is None and self.weights is None:
            return
        if (
            settings is None
            or self.weights is None
            or self.model_family != settings.model_name.partition("/")[0]
            or self.expert_replay is None
            or self.expert_replay.enabled != settings.attention.expert_replay
            or bool(settings.kernel_overrides) != (self.kernel_binding is not None)
            or self.weights.backend != settings.transfer_backend
            or self.weights.transfer_dtype != settings.transfer_dtype
            or self.weights.match_inkling2_hf_export_dtypes != settings.match_inkling2_hf_export_dtypes
        ):
            raise ValueError("Generator worker differs from the RL numerical request")
        verify_generator_sampling(settings, self.vllm_config)
        _check_launch_option(self.server_command, "--logprobs-mode", settings.logprobs_mode)
        extension = _worker_extension(settings, self.weights, self.server_env)
        _check_launch_option(self.server_command, "--worker-extension-cls", extension)
        if settings.generator_dtype is not None:
            _check_launch_option(self.server_command, "--dtype", settings.generator_dtype)

    def build(self) -> tuple[Any, Any]:
        self._check_kernel_worker()
        self._check_managed_launch()
        if self.model_family == "qwen3" or self.qwen3_request is not None:
            from titaninfra.rl.numerics import verify_replica_fields

            request = self.qwen3_request
            if (
                type(request) is not _Qwen3GeneratorRequest
                or self.model_family != "qwen3"
                or self.renderer_family != "qwen3"
                or type(self.replica_index) is not int
                or self.replica_index != 0
                or len(request.command) < 3
                or self.hf_ckpt_path != request.command[2]
                or self.server_command != request.command
                or self.server_port != request.port
                or self.server_env != request.env
                or self.kernel_binding != request.binding
            ):
                raise ValueError("Qwen3 generator launch does not match its RL request")
            verify_replica_fields(request.replica, self.vllm_config)
        server_env = dict(self.server_env)
        if self.device_id is not None:
            actual = os.environ.get("CUDA_VISIBLE_DEVICES")
            if actual != self.device_id or server_env.get("CUDA_VISIBLE_DEVICES", actual) != actual:
                raise ValueError(
                    f"generator replica {self.replica_index} expected CUDA_VISIBLE_DEVICES={self.device_id}, "
                    f"got worker mask {actual!r} and server mask {server_env.get('CUDA_VISIBLE_DEVICES', actual)!r}"
                )
            if _cuda_device_count() != 1:
                raise ValueError(f"generator replica {self.replica_index} requires exactly one visible CUDA device")
            server_env["CUDA_VISIBLE_DEVICES"] = actual
            if self.logging_enabled:
                logger.info("RL generator replica=%s CUDA_VISIBLE_DEVICES=%s", self.replica_index, actual)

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
        service_type = GeneratorService
        if self.model_family == "inkling2_loop" and vllm_config.image_inputs:
            from titaninfra.rl.backends.vllm.inkling_base import MiniBaseGeneratorService

            if (
                not inkling_base.environment()
                or any(server_env.get(key) != value for key, value in inkling_base.environment().items())
                or inkling_base.WORKER not in self.server_command
            ):
                raise ValueError("Mini Base generator must use the bound HF export and loader")
            service_type = MiniBaseGeneratorService
        service = service_type(
            vllm_config,
            detokenize=renderer.detokenize,
            parse_completion=renderer.parse_completion,
            expert_replay=self.expert_replay,
            weights=self.weights,
            final_version=self.final_version,
            **({"kernel_binding": self.kernel_binding} if self.kernel_binding is not None else {}),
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
) -> tuple[tuple[str, ...], int, tuple[tuple[str, str], ...]]:
    """Default dev-mode ``vllm serve`` launch spec for the P2 generator.

    The flags follow the locked vLLM 0.35 server build; the pinned HF
    snapshot doubles as the served model path and the client ``base_url``
    port as the server port. The factory verifies the generator proc's
    bootstrap mask before passing it to the server subprocess. Co-located
    runs additionally set ``NCCL_MULTI_RANK_GPU_ENABLE=1`` on this launch
    contract (the same switch as the role bootstrap envs): the server joins
    the weight-publish communicator that shares its card with a trainer
    rank, and the env must be self-consistent even though the subprocess
    would also inherit it. Static disjoint specs keep only
    ``VLLM_SERVER_DEV_MODE=1``.
    """
    from titaninfra.rl.numerics import verify_worker_numerics

    generator_config = _replica_generator_config(config, replica_index)
    settings = verify_worker_numerics(config, (generator_config,))
    port = urlsplit(generator_config.base_url).port
    if port is None:  # The replica helper already enforces this contract.
        raise ValueError("generator replica requires an explicit HTTP port")
    max_num_seqs = generator_config.max_num_seqs
    executable = "vllm"
    model_args = ()
    trust_args = ("--trust-remote-code",)
    startup_env = ()
    mini_base = settings.mini_base
    dspark_mode = generator_config.inkling2_dspark
    if dspark_mode is not None and config.model.name != "inkling2_loop/Mini":
        raise ValueError("factory DSpark requires the built-in Inkling-2-Mini server")
    if factory_draft is not None and dspark_mode is None:
        raise ValueError("factory DSpark launch receipt requires generator.inkling2_dspark='factory'")
    if config.model.family == "inkling2_loop":
        from titaninfra.recipes.action.assets import read_override
        from titaninfra.rl.weights.inkling_hf import CONFIG_ENV, SOURCE_ENV

        override = read_override(hf_ckpt_path, "inkling2_loop")
        if mini_base:
            if override:
                raise ValueError("Mini Base image GRPO cannot use an Action vocabulary override")
            hf_ckpt_path, model_args, startup_env = inkling_base.launch_spec(config, generator_config, hf_ckpt_path)
            trust_args = ()
        elif override:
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
        str(generator_config.max_model_len or DEFAULT_SERVER_MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(generator_config.gpu_memory_utilization),
        "--max-num-seqs",
        str(max_num_seqs),
        "--weight-transfer-config",
        f'{{"backend":"{config.weights.backend}"}}',
    ) + (
        ("--enforce-eager",) if generator_config.enforce_eager else ()
    ) + (
        ("--enable-prefix-caching",)
        if generator_config.enable_prefix_caching
        else ("--disable-prefix-caching",)
    ) + (
        ("--enable-prompt-tokens-details",) if generator_config.inkling2_r3_cache_isolation else ()
    ) + (
        ("--async-scheduling",)
        if generator_config.async_scheduling
        else ("--no-async-scheduling",)
    ) + (
        ("--max-num-batched-tokens", str(generator_config.max_num_batched_tokens))
        if generator_config.max_num_batched_tokens is not None
        else ()
    ) + (
        ("--enable-sleep-mode",) if generator_config.enable_sleep_mode else ()
    ) + (
        ("--sleep-mode-offload-cudagraph",)
        if generator_config.sleep_mode_offload_cudagraph
        else ()
    ) + (
        # The frozen inference-only weights are not resent, so the server
        # has to be told to keep them.
        ("--sleep-preserve-parameter-names", *generator_config.sleep_preserve_parameter_names)
        if generator_config.sleep_preserve_parameter_names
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
    if dspark_mode is not None and resolve_schedule(config.train, rl=True).rl.spec_decode_metrics:
        command += ("--per-request-spec-decode-metrics", "summary")
    autotune = generator_config.enable_flashinfer_autotune
    if autotune is not None:
        command += ("--enable-flashinfer-autotune" if autotune else "--disable-flashinfer-autotune",)
    module = _DIGEST_MODULE
    mode = config.weights.full_checksum_mode
    extension = _worker_extension(settings, config.weights, startup_env)
    if extension is not None:
        command += ("--worker-extension-cls", extension)
    env = (("VLLM_SERVER_DEV_MODE", "1"),) + (
        (_NCCL_MULTI_RANK_GPU_ENV,) if config.resources.is_colocated else ()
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
            ("VLLM_PLUGINS", f"inkling2_rl,{inkling_base.LOADER}" if mini_base else "inkling2_rl"),
            ("TITANINFRA_INKLING2_RL", "1"),
            ("PYTHONPATH", _inkling2_plugin_pythonpath()),
        )
    if config.model.kernels.overrides:
        from titaninfra.rl.services.generator_kernels import bind_generator_kernels

        command = bind_generator_kernels(config, command, replica_index=replica_index)
    return command, port, env + startup_env


def _inkling2_plugin_pythonpath() -> str:
    """Expose the inkling2_rl vLLM entry point on PYTHONPATH without pip install.

    ``VLLM_PLUGINS`` filters importlib entry points in group
    ``vllm.general_plugins``; writing a standard ``.dist-info`` directory into a
    private shim directory on ``PYTHONPATH`` makes ``plugin()`` discoverable in
    every vLLM server process (API server, EngineCore, worker) without touching
    site-packages.
    """
    import tempfile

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
            f"{inkling_base.LOADER} = titaninfra.rl.backends.vllm.inkling_base:register_loader\n"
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

    if env := inkling_base.environment():
        from monarch.actor import default_bootstrap_cmd, this_host

        return this_host().spawn_procs(
            per_host={"cpus": num_workers},
            bootstrap_command=default_bootstrap_cmd().with_env({**env, "CUDA_VISIBLE_DEVICES": ""}),
        )
    return spawn_cpu_procs(num_workers)


def _spawn_vector_rollout_mesh(num_workers: int) -> Any:
    """Keep vector rollout clients off all three dedicated GPU pools."""
    from monarch.actor import default_bootstrap_cmd, this_host

    return this_host().spawn_procs(
        per_host={"cpus": num_workers},
        bootstrap_command=default_bootstrap_cmd().with_env({"CUDA_VISIBLE_DEVICES": ""}),
    )


_COMPILER_CACHE_ENV_KEYS = (
    "TITANINFRA_COMPILE_CACHE_MODE",
    LAUNCH_ID_ENV,
    *COMPILER_CACHE_PATHS,
    *COMPILER_CACHE_OPTIONS,
)
_FLASHINFER_LAUNCHERS = ("FLASHINFER_NVCC_LAUNCHER", "FLASHINFER_CXX_LAUNCHER")


def _gpu_bootstrap_command(
    device_ids: Sequence[str], *, is_colocated: bool, extra_env: Mapping[str, str] | None = None,
) -> Any:
    """Forward explicit cache paths and compiler controls before interpreter startup."""
    from monarch.actor import default_bootstrap_cmd
    from torchtitan.rl.actors.monarch.provisioning import PerHostProvisioner

    # Monarch inherits the spawning host's environment. It may predate the
    # driver's cache selection. Leave unset keys to the host and backend.
    env = {key: os.environ[key] for key in _COMPILER_CACHE_ENV_KEYS if key in os.environ}
    env.update(inkling_base.environment())
    # Launcher commands are bootstrap-only and must stay out of compiler receipts.
    if env.get("TITANINFRA_COMPILE_CACHE_MODE") == "auto":
        launchers = {key: value for key in _FLASHINFER_LAUNCHERS if (value := os.environ.get(key, "")).strip()}
        if launchers:
            env.update(launchers)
            controls = ("CCACHE_DIR", "CCACHE_NAMESPACE", "CCACHE_READONLY", "CCACHE_DISABLE")
            env.update({key: os.environ[key] for key in controls if key in os.environ})
    mask = PerHostProvisioner(device_ids).allocate(len(device_ids))
    env.update(_merge_role_bootstrap_env(mask, is_colocated=is_colocated))
    if extra_env:
        env.update(extra_env)
    if not valid_launch_id(env.get(LAUNCH_ID_ENV)):
        env.pop(LAUNCH_ID_ENV, None)
    return default_bootstrap_cmd().with_env(env)


def _spawn_rank_mesh(
    device_ids: Sequence[str], *, is_colocated: bool = False, extra_env: Mapping[str, str] | None = None,
) -> Any:
    """Give one rank per GPU a shared ordered role mask, before importing torch."""
    from monarch.actor import this_host
    from torchtitan.rl.actors.monarch.provisioning import _preimport_torch

    return this_host().spawn_procs(
        per_host={"gpus": len(device_ids)},
        bootstrap=_preimport_torch,
        bootstrap_command=_gpu_bootstrap_command(device_ids, is_colocated=is_colocated, extra_env=extra_env),
    )


def _spawn_trainer_mesh(device_ids: Sequence[str], *, is_colocated: bool) -> Any:
    """Use the whole ordered trainer mask for torch-elastic local ranks."""
    from titaninfra.rl.weights.inkling_readback import OPT_IN

    readback = {OPT_IN: "1"} if os.environ.get(OPT_IN) == "1" else None
    return _spawn_rank_mesh(device_ids, is_colocated=is_colocated, extra_env=readback)


def _spawn_generator_meshes(device_ids: Sequence[str], *, is_colocated: bool = False) -> Iterable[Any]:
    from monarch.actor import this_host
    from torchtitan.rl.actors.monarch.provisioning import _bootstrap_generator

    host_mesh = this_host()
    for device_id in device_ids:
        yield host_mesh.spawn_procs(
            per_host={"gpus": 1},
            bootstrap=_bootstrap_generator,
            bootstrap_command=_gpu_bootstrap_command([device_id], is_colocated=is_colocated),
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


@dataclasses.dataclass(slots=True)
class _PackedStream:
    builder: LocalGroupBatchBuilder
    distributor: PackedGroupDistributor
    config: RLConfig
    version: int | None = None
    batch_index: int = 0
    group_count: int = 0
    group_indices: dict[str, int] = dataclasses.field(default_factory=dict)

    async def accumulate(self, groups: Sequence[RolloutGroup], expected_version: int) -> None:
        from titaninfra.rl.services.group_packing import GroupPackingInput
        from titaninfra.rl.services.trainer import _build_training_sample_group, _stream_behavior_version

        if self.version is None or self.version != expected_version:
            raise RuntimeError("global stream packing requires an open update at the expected policy version")
        max_age = getattr(self.config.schedule, "max_policy_age", 0)
        inputs = []
        for group in groups:
            index = self.group_indices.get(group.group_id)
            if index is None:
                index = len(self.group_indices)
                self.group_indices[group.group_id] = index
            inputs.append(
                GroupPackingInput(
                    group.group_id,
                    _stream_behavior_version(group, expected_version, max_age),
                    _build_training_sample_group(group, self.config.algorithm, index, collect_block_ids=False),
                )
            )
        batch = self.builder.build(update_key=expected_version, batch_index=self.batch_index, groups=inputs)
        await self.distributor.dispatch(batch, expected_version=expected_version)
        self.batch_index += 1
        self.group_count += len(inputs)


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
        self._packed_stream: _PackedStream | None = None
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

    async def initialize(self, config: RLConfig) -> dict[str, Any] | None:
        from titaninfra.monitoring.experiment import validate_trainer_performance

        results = self._rank_results("initialize", await self._actor.initialize.call())
        # Older services and runs without worker logging return no receipt.
        if all(value is None for value in results):
            return None
        try:
            receipts = [validate_trainer_performance(config, value) for value in results]
        except ValueError as error:
            raise RuntimeError("trainer ranks returned invalid or missing performance receipts") from error
        if any(receipt != receipts[0] for receipt in receipts[1:]):
            raise RuntimeError("trainer ranks returned inconsistent performance receipts")
        return receipts[0]

    async def bind_global_stream_packing(self, config: RLConfig) -> None:
        if config.stream_training is None:
            raise ValueError("global stream packing requires stream_training to be configured")
        from titaninfra.rl.services.group_distribution import PackedGroupDistributor
        from titaninfra.rl.services.group_packing import LocalGroupBatchBuilder
        from titaninfra.rl.services.trainer import _default_batcher_factory

        options = self._rank_results("packed_stream_options", await self._actor.packed_stream_options.call())
        first = options[0]
        if not isinstance(first, Mapping) or any(value != first for value in options[1:]):
            raise RuntimeError("trainer ranks returned inconsistent packer options")
        kwargs = first["batcher_kwargs"]
        builder = LocalGroupBatchBuilder(
            batcher_factory=_default_batcher_factory,
            batcher_kwargs=kwargs,
            dp_shard=first["dp_shard"],
            spread_sparse=first["spread_sparse"],
        )
        distributor = await PackedGroupDistributor.bind(
            self._actor,
            dp_degree=kwargs["dp_degree"],
            pp_degree=first["pp_degree"],
            num_pp_microbatches=kwargs["num_pp_microbatches"],
        )
        self._packed_stream = _PackedStream(builder, distributor, config)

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
        return self._training_result("train_with_metrics", result_mesh)

    async def train_stream_with_metrics(self, batches: Any, expected_version: int) -> Any:
        if self._packed_stream is None:
            result_mesh = await self._actor.train_stream_with_metrics.call(batches, expected_version)
            return self._training_result("train_stream_with_metrics", result_mesh)
        if not batches or not all(batches):
            raise ValueError("stream training requires one or more nonempty dispatches")
        await self.begin_stream(expected_version)
        try:
            for groups in batches:
                await self.accumulate_stream(groups, expected_version)
            return await self.finalize_stream(expected_version)
        except BaseException as error:
            try:
                await self.abort_stream(expected_version)
            except Exception as abort_error:
                error.add_note(f"failed to abort global stream packing: {abort_error}")
            raise

    async def begin_stream(self, expected_version: int) -> None:
        self._rank_results("begin_stream", await self._actor.begin_stream.call(expected_version))
        if self._packed_stream is not None:
            self._packed_stream.version = expected_version
            self._packed_stream.batch_index = 0
            self._packed_stream.group_count = 0

    async def accumulate_stream(self, groups: Any, expected_version: int) -> None:
        if self._packed_stream is not None:
            await self._packed_stream.accumulate(groups, expected_version)
            return
        mesh = await self._actor.accumulate_stream.call(groups, expected_version)
        receipts = self._rank_results("accumulate_stream", mesh)
        expected = tuple(group.group_id for group in groups)
        first = receipts[0]
        if (
            not isinstance(first, Mapping) or first.get("group_ids") != expected
            or any(value != first for value in receipts[1:])
            or type(first.get("batch_index")) is not int or first["batch_index"] < 0
            or type(first.get("loss_tokens")) is not int or first["loss_tokens"] <= 0
            or type(first.get("routing_tokens")) is not int or first["routing_tokens"] < 0
        ):
            raise RuntimeError("missing or inconsistent stream batch receipts across trainer ranks")

    async def finalize_stream(self, expected_version: int) -> Any:
        result = self._training_result("finalize_stream", await self._actor.finalize_stream.call(expected_version))
        if self._packed_stream is not None:
            self._packed_stream.version = None
        return result

    async def abort_stream(self, expected_version: int) -> None:
        self._rank_results("abort_stream", await self._actor.abort_stream.call(expected_version))
        if self._packed_stream is not None:
            self._packed_stream.version = None

    def _training_result(self, operation: str, result_mesh: Any) -> Any:
        results = self._rank_results(operation, result_mesh)
        version = self._agreed_version([getattr(result, "policy_version", None) for result in results])
        rank_metrics = [getattr(result, "metrics", None) for result in results]
        if any(not isinstance(metrics, Mapping) for metrics in rank_metrics):
            raise TypeError(
                "every trainer rank must return a metrics mapping, got "
                f"{[type(metrics).__name__ for metrics in rank_metrics]}"
            )
        from titaninfra.rl.services.trainer import TrainStepResult

        columns = [getattr(result, "lance_columns", None) for result in results]
        return TrainStepResult(
            policy_version=version,
            metrics=combine_rank_metrics(rank_metrics),
            lance_columns=(
                tuple(c[0] for c in columns) if all(isinstance(c, tuple) and len(c) == 1 for c in columns) else None
            ),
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
        # The pool checks the rank-zero receipt against its live replicas.
        # A dissenting sender would otherwise be hidden by reduction to rank zero.
        counts = [getattr(receipt, "num_generators", None) for receipt in receipts]
        if any(type(count) is not int or count < 1 for count in counts) or len(set(counts)) != 1:
            raise RuntimeError(f"trainer publish_weights returned invalid receiver counts: {counts!r}")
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


async def _start_generator_actors(
    actors: Sequence[Any],
    version: int,
    draft_binding: DraftBinding | None,
    *,
    mini_base: tuple[str, tuple[str, ...]] | None = None,
) -> None:
    """Verify every warm acknowledgement before releasing the first replica."""
    bootstrap = None
    if version == 0 and draft_binding is not None and draft_binding.warm_manifest_sha256 is not None:
        bootstrap = draft_binding.bootstrap_export()

    async def start_replica(actor: Any) -> Any:
        if mini_base is not None:
            return await actor.start.call_one()
        if bootstrap is not None:
            return await actor.start.call_one(bootstrap_draft=bootstrap)
        if draft_binding is not None and version > 0:
            return await actor.start.call_one(admission_version=version)
        return await actor.start.call()

    starts = [asyncio.create_task(start_replica(actor)) for actor in actors]
    try:
        started = await asyncio.gather(*starts)
        if mini_base is not None:
            from titaninfra.rl.backends.vllm.inkling_base import verify_replicas

            verify_replicas(mini_base[0], started, mini_base[1])
        if bootstrap is not None:
            draft_binding.validate_bootstrap(bootstrap, started, len(actors))
            path = draft_binding.root.parent / "warm-start-v0.json"
            with path.open("x", encoding="utf-8") as stream:
                json.dump({"policy_version": 0, "replicas": started}, stream, sort_keys=True, allow_nan=False)
                stream.write("\n")
            pair = (0, started[0]["target_inventory_sha256"], started[0]["resident_draft_sha256"])
            starts = [asyncio.ensure_future(actor.activate_pair.call_one(*pair)) for actor in actors]
            await asyncio.gather(*starts)
    except BaseException:
        for task in starts:
            task.cancel()
        await asyncio.gather(*starts, return_exceptions=True)
        raise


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

    async def restore(
        self, version: int, receipt: Any, *, check_pair: Callable[[Any], None] | None = None
    ) -> Any:
        return await self._pool.restore(version, receipt, check_pair=check_pair)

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

    def stop(self) -> bool:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=30)
        return not self._thread.is_alive()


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
    plugin API. A test device list must agree with any configured IDs.
    For an :class:`~titaninfra.config.ActorEnvironmentConfig` recipe: the
    environment actor runs on its own CPU mesh sized by the config's
    ``workers``, spawned before the rollout actor that holds its handle; the
    same count is passed to that actor as ``environment_workers``. A vector
    recipe instead allocates one process per dedicated environment GPU,
    with no training process group. An inline recipe skips the mesh.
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
        planned_shapes: ShapeReport | None = None,
        planned_draft: AdamWConfig | DistMuonConfig | None = None,
        global_stream_packing: bool = False,
    ) -> None:
        if not isinstance(config, RLConfig):
            raise TypeError(f"MonarchRuntime expects an RLConfig recipe, got {type(config).__name__}")
        if type(global_stream_packing) is not bool:
            raise TypeError("global_stream_packing must be a bool")
        _reject_unverified_rl_image_budget(config.renderer)
        if hf_ckpt_path is not None and not isinstance(hf_ckpt_path, str):
            raise TypeError(f"hf_ckpt_path must be a string or None, got {hf_ckpt_path!r}")
        if run_identity is not None and not isinstance(run_identity, RunIdentity):
            raise TypeError("run_identity must be a RunIdentity or None")
        # Direct callers can bypass the RLTrainer launch validation.
        config = RLConfig.model_validate(config)
        validate_rl_mesh(config)
        _resolve_renderer_family(config)
        if rl_worker(config.model).qwen3_chat:
            _qwen3_chat_renderer(_require_ckpt_path(hf_ckpt_path))
        self._planned_shapes = planned_shapes
        self._planned_draft = planned_draft
        self._run_identity = run_identity
        self._config = config
        self._plan = resolve_schedule(config.train, rl=True)
        self._hf_ckpt_path = hf_ckpt_path
        self._explicit_device_ids = validate_device_ids(device_ids)
        self._spawn_rollout_mesh = spawn_rollout_mesh
        self._spawn_env_mesh = spawn_env_mesh
        self._spawn_gpu_meshes = spawn_gpu_meshes
        self._setup_elastic_env = setup_elastic_env
        self._controller_factory = controller_factory
        self._global_stream_packing = global_stream_packing

        self._closed = False
        self._teardown_confirmed = False
        self._step_lock = asyncio.Lock()
        self._initial_state: dict[str, Any] | None = None
        self.trainer_performance: dict[str, Any] | None = None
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
    def teardown_confirmed(self) -> bool:
        """True only after close has confirmed all drains, mesh stops and owned loop exit."""
        return self._teardown_confirmed

    @property
    def initial_state(self) -> dict[str, Any]:
        if self._initial_state is None:
            raise RuntimeError("MonarchRuntime has not restored its initial state")
        return dict(self._initial_state)

    def run_step(
        self, samples: Sequence[Sample], *, force_checkpoint: bool = False,
        refill: Callable[[int], Sequence[Sample]] | None = None,
    ) -> Any:
        """Run one synchronous controller step on the runtime's event loop.

        When ``plan.rl.needs_rollout_groups`` is set, the controller
        also attaches the raw resolved rollout groups to the result; the
        lightweight metrics dict is filled either way once groups resolve.
        """
        if self._closed:
            raise RuntimeError("MonarchRuntime is closed; run_step is refused")
        if isinstance(self._config.schedule, PipelinedConfig):
            raise ControllerStateError(_PIPELINE_SYNC_API_REFUSAL)
        return self._submit(self._run_step_async(samples, force_checkpoint=force_checkpoint, refill=refill)).result()

    def _async_controller(self) -> AsyncController:
        if self._closed or not isinstance(self._config.schedule, AsyncConfig):
            raise ControllerStateError("requires an open AsyncConfig runtime")
        return self._controller

    def submit_step(self, samples: Sequence[Sample]) -> int:
        controller = self._async_controller()
        return self._submit(
            controller.submit_step(samples, include_groups=self._plan.rl.needs_rollout_groups)
        ).result()

    @property
    def available_group_slots(self) -> int:
        return self._async_controller().available_group_slots

    def submit_group(
        self, sample: Sample, *, include_groups: bool = False, reserve_for_checkpoint: bool = False,
    ) -> int:
        controller = self._async_controller()
        options = {"reserve_for_checkpoint": True} if reserve_for_checkpoint else {}
        return self._submit(
            controller.submit_group(
                sample, include_groups=include_groups or self._plan.rl.needs_rollout_groups, **options,
            )
        ).result()

    def seal_group_input(self) -> None:
        self._submit(self._async_controller().seal_group_input()).result()

    def commit_next(
        self, *, force_checkpoint: bool = False, timeout: float | None = None,
        wait_for_group_progress: bool = False,
    ) -> Any:
        options = {"force_checkpoint": True} if force_checkpoint else {}
        if wait_for_group_progress:
            options["wait_for_group_progress"] = True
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
        ``include_groups`` is bridged from ``plan.rl.needs_rollout_groups``
        exactly like ``run_step``.
        """
        if self._closed:
            raise RuntimeError("MonarchRuntime is closed; prepare_step is refused")
        self._require_pipelined_schedule("prepare_step")
        if self._plan.rl.needs_rollout_groups:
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

    async def _run_step_async(
        self, samples: Sequence[Sample], *, force_checkpoint: bool = False,
        refill: Callable[[int], Sequence[Sample]] | None = None,
    ) -> Any:
        options: dict[str, Any] = {"force_checkpoint": True} if force_checkpoint else {}
        if refill is not None:
            options["refill"] = refill
        async with self._step_lock:
            if self._plan.rl.needs_rollout_groups:
                return await self._controller.run_step(samples, include_groups=True, **options)
            # Legacy shape: no keyword is forwarded so existing controller
            # fakes (and any custom controller without the opt-in parameter)
            # keep working unchanged.
            return await self._controller.run_step(samples, **options)

    def run_rollout_test(
        self,
        samples: Sequence[Sample],
        *,
        include_groups: bool = False,
        request_seed: int | None = None,
        global_evaluation: bool = False,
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
        return self._submit(
            self._run_rollout_test_async(
                samples, include_groups=include_groups, request_seed=request_seed,
                global_evaluation=global_evaluation,
            )
        ).result()

    async def _run_rollout_test_async(
        self,
        samples: Sequence[Sample],
        *,
        include_groups: bool = False,
        request_seed: int | None = None,
        global_evaluation: bool = False,
    ) -> Any:
        async with self._step_lock:
            options = {} if request_seed is None else {"request_seed": request_seed}
            if type(global_evaluation) is not bool:
                raise TypeError("global_evaluation must be a Boolean")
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
            return
        self._closed = True
        budget = self._config.resources.shutdown_timeout_seconds
        confirmed = False
        try:
            future = self._submit(self._close_async())
            try:
                confirmed = future.result(timeout=budget + _TEARDOWN_GRACE_SECONDS) is True
            except concurrent.futures.TimeoutError:
                future.cancel()
                logger.error(
                    "close exceeded the shutdown budget (%.3fs); continuing with loop stop",
                    budget,
                )
        finally:
            if self._loop_thread is not None and not self._loop_thread.stop():
                confirmed = False
        # A late coroutine completion after a timeout must never publish success.
        self._teardown_confirmed = confirmed

    # -- provisioning ---------------------------------------------------------

    def _submit(self, coro: Awaitable[Any]) -> Any:
        # concurrent.futures.Future.result() works identically for the owned
        # loop thread and a caller-owned injected loop.
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    async def _start(self) -> None:
        config = self._config
        resources = config.resources

        self._phase = "resolving GPU allocation"
        planned_ids = resolve_device_ids(
            resources,
            check_available=self._spawn_gpu_meshes is None,
            device_ids=self._explicit_device_ids,
        )
        trainer_ids, generator_ids, environment_ids = plan_device_partition(planned_ids, resources)
        vector_factory = None
        if isinstance(config.environment, VectorEnvironmentConfig):
            if not isinstance(resources, DisjointGPUConfig) or not environment_ids:
                raise ValueError("vector environments require dedicated resources.environment_gpus")
            uuids = _allocation_uuids(planned_ids)
            vector_factory = _VectorEnvironmentActorFactory(
                config, tuple(environment_ids), tuple(uuids[item] for item in environment_ids), self._run_identity,
            )
        elif environment_ids:
            raise ValueError("resources.environment_gpus requires VectorEnvironmentConfig")
        servers = _generator_configs(config)
        numerics = resolve_numerics(config)
        kernel_binding = None
        if config.model.kernels.overrides:
            from titaninfra.rl.services.generator_kernels import GeneratorKernelBinding

            kernel_binding = GeneratorKernelBinding.from_config(config)
        self.gpu_topology = _gpu_topology(
            config, trainer_ids, generator_ids, servers, environment_ids=environment_ids,
        )
        if self._plan.enabled:
            logger.info("RL GPU topology %s", json.dumps(self.gpu_topology, sort_keys=True))

        self._phase = "resolving task identity"
        mini_base = None
        fixed_actions = None
        if numerics.mini_base:
            model_path = _require_ckpt_path(self._hf_ckpt_path)
            inkling_base.launch_spec(config, servers[0], model_path)
            fixed_actions = inkling_base.verified_fixed_actions(model_path)
            mini_base = model_path, tuple(server.base_url for server in servers)
        elif inkling_base.environment():
            raise ValueError("A Mini Base serving plan can only launch Mini image GRPO")
        checkpoint_step = None
        task_binding = bind_task_pair(
            config, self._hf_ckpt_path or "", self._run_identity.paths.attempt_root if self._run_identity else None
        )
        bound_checkpoint = uses_bound_checkpoint(config)
        private = None
        if config.mtp is not None and config.mtp.detached:
            private = _checkpoint_draft(config, planned=self._planned_draft)
        if bound_checkpoint:
            checkpoint_step = _bound_checkpoint_step(
                config, task_binding.digest if task_binding else None, draft=private
            )
        elif config.train.resume_from:
            from titaninfra.utils.resume import prepare_explicit_rl_resume

            train = config.train
            checkpoint_step = await asyncio.to_thread(
                prepare_explicit_rl_resume,
                Path(train.resume_from),
                Path(train.dump_folder) / train.ckpt_subdir,
                save_weights=self._plan.checkpoint.enabled,
            )
        if fixed_actions is not None and (not task_binding or not bound_checkpoint or checkpoint_step != 0):
            raise ValueError("Fixed Mini Base v0 actions cannot resume a checkpoint or run without task identity")
        factory_draft = None
        draft_binding = None
        dspark_kwargs = {}
        if config.generator.inkling2_dspark is not None:
            self._phase = "verifying factory DSpark source"
            factory_draft = await asyncio.to_thread(_factory_dspark_inputs, _require_ckpt_path(self._hf_ckpt_path))
            raw, source = factory_draft
            dspark_kwargs = {"dspark_raw_path": str(raw), "dspark_source": source}
            if config.generator.inkling2_dspark == "online":
                from titaninfra.rl.inkling2_draft_export import hash_target_snapshot
                from titaninfra.rl.inkling2_draft_publication import DraftBinding

                if (
                    private is None or self._run_identity is None
                    or Path(config.mtp.raw_model_path).resolve(strict=True) != raw
                ):
                    raise ValueError("online DSpark requires an attempt identity and a shared factory source")
                self._phase = "binding online DSpark to the converted target"
                root = self._run_identity.paths.attempt_root.resolve() / "drafts"
                model_digest = await asyncio.to_thread(hash_target_snapshot, Path(self._hf_ckpt_path))
                draft_binding = DraftBinding(
                    root, model_digest, private.recipe_sha256,
                    warm_manifest_sha256=config.mtp.warm_start_manifest_sha256,
                    warm_target_pair_sha256=config.generator.inkling2_warm_target_pair_sha256,
                )
                root.mkdir(mode=0o700, exist_ok=False)
                dspark_kwargs["draft_binding"] = draft_binding
        spawn_rollout = self._spawn_rollout_mesh or (
            _spawn_vector_rollout_mesh if vector_factory else _default_spawn_rollout_mesh
        )
        self._phase = "spawning meshes"
        # One rollout ActorMesh with N procs: the router routes each group to
        # exactly one rank, so the mesh stays a single owned/closed object.
        self._rollout_mesh = spawn_rollout(resources.rollout_workers)
        environment_workers = 0
        if vector_factory:
            environment_workers = len(environment_ids)
            # Reuse the ordered GPU mask provisioner, without torch-elastic
            # setup. These ranks own independent simulators.
            self._environment_mesh = _spawn_rank_mesh(environment_ids)
        elif isinstance(config.environment, ActorEnvironmentConfig):
            environment_workers = config.environment.workers
            spawn_env = self._spawn_env_mesh or _default_spawn_rollout_mesh
            self._environment_mesh = spawn_env(environment_workers)

        if self._spawn_gpu_meshes is None:
            # Retain every handle immediately so a later spawn failure closes
            # the trainer and all successfully started replicas.
            self._trainer_mesh = _spawn_trainer_mesh(trainer_ids, is_colocated=resources.is_colocated)
            self._generator_meshes.extend(
                _spawn_generator_meshes(generator_ids, is_colocated=resources.is_colocated)
            )
        else:
            service_ids = trainer_ids + generator_ids if vector_factory else planned_ids
            self._trainer_mesh, self._generator_meshes = self._spawn_gpu_meshes(service_ids)

        meshes = [self._trainer_mesh, *self._generator_meshes]
        if vector_factory:
            meshes.extend((self._environment_mesh, self._rollout_mesh))
        if (
            len(self._generator_meshes) != len(generator_ids)
            or any(mesh is None for mesh in meshes)
            or len({id(mesh) for mesh in meshes}) != len(meshes)
        ):
            raise ValueError("Monarch must provide a distinct mesh for every GPU role and generator replica")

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
        identity_kwargs: _ActorIdentity = {}
        if self._run_identity is not None:
            identity_kwargs["run_identity"] = self._run_identity
        if task_binding is not None:
            identity_kwargs["task_binding"] = task_binding
        self._trainer_actor = self._trainer_mesh.spawn(
            "trainer", TrainerActor, TrainerServiceFactory(
                config, ckpt_path, trainer_device_ids=tuple(trainer_ids), **identity_kwargs,
                planned_shapes=self._planned_shapes,
                draft_optimizer=private,
                **({"checkpoint_step": checkpoint_step} if checkpoint_step is not None else {}),
                **({"draft_binding": draft_binding} if draft_binding is not None else {}),
            )
        )
        for index, mesh in enumerate(self._generator_meshes):
            name = "generator" if len(self._generator_meshes) == 1 else f"generator_{index}"
            server_options = {"factory_draft": factory_draft} if factory_draft is not None else {}
            command, port, env = _default_generator_server_spec(config, ckpt_path, index, **server_options)
            factory = GeneratorServiceFactory(
                vllm_config=servers[index],
                numerics=numerics,
                replica_index=index,
                device_id=generator_ids[index],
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
                logging_enabled=self._plan.enabled,
                kernel_binding=kernel_binding,
                qwen3_request=(
                    _Qwen3GeneratorRequest(_replica_generator_config(config, index), command, port, env, kernel_binding)
                    if config.model.family == "qwen3" else None
                ),
                **dspark_kwargs,
                **({**identity_kwargs, "monitor_config": self._plan.diagnostics.resources} if identity_kwargs else {}),
            )
            self._generator_actors.append(mesh.spawn(name, GeneratorActor, factory))
        if environment_workers:
            self._environment_actor = self._environment_mesh.spawn(
                "environment", EnvironmentActor, vector_factory or EnvironmentActorFactory(config, **identity_kwargs)
            )
            if vector_factory:
                self._phase = "checking vector environment GPU bindings"
                workers = await vector_factory.verify_workers(self._environment_actor)
                self.gpu_topology["environment_workers"] = workers
                if self._plan.enabled:
                    logger.info("RL environment GPU bindings %s", json.dumps(workers, sort_keys=True))
                self._phase = "spawning rollout actors"
        rollout_spawn_kwargs: dict[str, Any] = {
            "generator": (
                self._generator_actors[0]
                if len(self._generator_actors) == 1
                else self._generator_actors
            ),
        }
        if not self._plan.enabled:
            rollout_spawn_kwargs["log_sessions"] = False
        elif resources.global_rollout_pool and (
            self._plan.rl.needs_rollout_groups or self._plan.diagnostics.resources.vllm_scrape
        ):
            rollout_spawn_kwargs["trace_credits"] = True
        if environment_workers:
            # Monarch ships the handle out-of-band as a remote reference,
            # exactly like the generator handle above. The configured mesh
            # size travels next to it as the explicit lease count; nothing
            # downstream infers it from the handle's shape.
            rollout_spawn_kwargs["environment"] = self._environment_actor
            rollout_spawn_kwargs["environment_workers"] = environment_workers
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
        trainer_service = _TrainerServiceAdapter(self._trainer_actor, trainer_ranks=resources.trainer_gpus)
        self.trainer_performance = await trainer_service.initialize(config)
        if self._global_stream_packing:
            self._phase = "binding global stream packing"
            await trainer_service.bind_global_stream_packing(config)
        self._phase = "reading trainer resume state"
        resumed = await trainer_service.resume_state()
        if not isinstance(resumed, Mapping):
            raise TypeError(f"trainer resume_state must be a mapping, got {type(resumed).__name__}")
        self._initial_state = dict(resumed)
        if isinstance(config.schedule, SyncConfig):
            # Reject an exhausted restore before starting the pool or replaying weights.
            restored_empty_steps(resumed, config.schedule.max_consecutive_empty_steps)
        ledger_path = getattr(config.environment, 'turn_ledger', None)
        if ledger_path or 'turn_ledger' in resumed:
            from titaninfra.rl.agent.ledger import TurnLedger

            self._initial_state['turn_ledger'] = TurnLedger.resume(ledger_path, resumed).identity
        version = self._initial_state.get("policy_version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"resume policy_version must be a nonnegative integer, got {version!r}")
        if fixed_actions is not None and version != 0:
            raise ValueError("A restored policy cannot replay fixed Mini Base v0 actions")

        if isinstance(resources, ColocatedGPUConfig) and resources.release_trainer_cache_before_generator_start:
            # Initialization includes checkpoint restoration. Only the validated
            # committed policy is live, and no generator has started yet.
            self._phase = "releasing trainer CUDA cache before generator startup"
            await trainer_service.release_unused_memory()

        self._phase = "starting generators"

        await _start_generator_actors(self._generator_actors, version, draft_binding, mini_base=mini_base)

        if version > 0:
            self._phase = "replaying committed weights"
            generator_service = _GeneratorServiceAdapter(self._generator_actors)
            # Online replicas already paused inside start, before becoming callable.
            if draft_binding is None:
                await generator_service.pause(mode="wait", clear_cache=True)
            receipt = await trainer_service.publish_weights(version)

            def check_pair(proof: Any) -> None:
                assert draft_binding is not None
                restored = dict(
                    self._initial_state,
                    weight_receipt=dataclasses.asdict(receipt),
                    weight_verification=dataclasses.asdict(proof),
                )
                draft_binding.validate_restored_pair(self._initial_state, restored, len(self._generator_actors))

            if draft_binding is not None:
                verification = await generator_service.restore(version, receipt, check_pair=check_pair)
            else:
                verification = await generator_service.restore(version, receipt)
            if bound_checkpoint:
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
        if config.stream_training is not None:
            controller_kwargs["stream_training"] = config.stream_training
        if resources.max_concurrent_rollout_groups > 1:
            controller_kwargs["max_concurrent_rollout_groups"] = (
                resources.max_concurrent_rollout_groups
            )
        if isinstance(config.schedule, AsyncConfig):
            controller_kwargs["config"] = config.schedule
            controller_kwargs["rollout_timeout"] = config.environment.timeout_seconds
            if controller_factory is AsyncController:
                controller_kwargs["monitor_event_loop_lag"] = (
                    self._plan.enabled and self._plan.diagnostics.resources.enabled
                )
            if config.schedule.group_mode and self._run_identity is not None:
                identity = self._run_identity
                controller_kwargs["group_run_attempt"] = (
                    f"{identity.run_id}/{identity.attempt}/{identity.restart_count}"
                )
        if config.stream_training is not None or (
            isinstance(config.schedule, AsyncConfig) and config.schedule.group_mode
        ):
            from titaninfra.rl.scheduling.stream_commit import verify_stream_publication

            controller_kwargs["publication_check"] = verify_stream_publication
        if pipelined:
            controller_kwargs["max_policy_age"] = config.schedule.max_policy_age
            if controller_factory is PipelinedController:
                controller_kwargs["log_events"] = self._plan.enabled
        if pipelined or config.physical_schedule is not ScheduleMode.STATIC_DISJOINT:
            controller_kwargs["schedule"] = config.physical_schedule
        from titaninfra.rl.services.rollout_router import RolloutGroupRouter

        self._controller = controller_factory(
            RolloutGroupRouter.from_actor(
                self._rollout_actors[0], resources.rollout_workers, log_sessions=self._plan.enabled
            ),
            trainer_service,
            _GeneratorServiceAdapter(self._generator_actors),
            config.algorithm,
            **controller_kwargs,
        )
        if getattr(self._plan.rl, "rollout_lance", False):
            self._controller.enable_lance_admission()
        monitor = self._plan.diagnostics.resources
        root = self._run_identity.paths.attempt_root if self._run_identity else None
        if root is not None and monitor.enabled and monitor.vllm_scrape:
            from titaninfra.rl.backends.vllm.http import UrllibTransport
            from titaninfra.rl.runtime.serving_health import watch_replicas

            replicas = [
                (actor, UrllibTransport(generator.base_url, monitor.scrape_timeout_seconds))
                for actor, generator in zip(self._generator_actors, servers, strict=True)
            ]
            self._serving_health = asyncio.create_task(watch_replicas(
                replicas, root / "serving_health.jsonl",
                interval=monitor.interval_seconds, timeout=monitor.scrape_timeout_seconds,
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

    async def _teardown_async(self, budget: float) -> bool:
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
        try:
            if self._serving_health is not None:
                self._serving_health.cancel()
                await asyncio.gather(self._serving_health, return_exceptions=True)
                self._serving_health = None
            health_seconds = now() - started
            controller_started = now()
            controller_closed = await self._close_controller(deadline)
            controller_seconds = now() - controller_started
            actors_started = now()
            actors_closed = await self._close_actors(deadline)
            actor_seconds = now() - actors_started
        finally:
            proc_idle = _proc_stop_idle_seconds()
            mesh_started = now()
            remaining = max(0.0, deadline - mesh_started)
            failures = await stop_meshes((mesh for _, mesh in meshes.values()), deadline=deadline)
            mesh_seconds = now() - mesh_started
            for mesh, exc in failures:
                logger.error(
                    "mesh stop failed (isolated): role=%s origin=%s error_type=%s mesh=%r: %s",
                    meshes[id(mesh)][0],
                    "driver_deadline" if isinstance(exc, _TeardownDeadlineExpired) else "mesh",
                    type(exc).__name__,
                    mesh,
                    exc,
                )
            if self._plan.enabled or failures:
                log = logger.warning if failures else logger.info
                log(
                    "RL teardown timings: budget_s=%.3f health_s=%.3f controller_s=%.3f actors_s=%.3f "
                    "mesh_budget_s=%.3f mesh_s=%.3f proc_stop_max_idle_s=%s mesh_failures=%d",
                    budget,
                    health_seconds,
                    controller_seconds,
                    actor_seconds,
                    remaining,
                    mesh_seconds,
                    proc_idle,
                    len(failures),
                )
            # Let cancellations of abandoned close/stop tasks settle before
            # the loop is stopped behind us.
            await asyncio.sleep(0)
        return controller_closed and actors_closed and not failures and now() <= deadline

    async def _close_controller(self, deadline: float) -> bool:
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
            return True
        aclose = getattr(controller, "aclose", None)
        if not callable(aclose):
            return True
        remaining = deadline - asyncio.get_running_loop().time()
        try:
            await aclose(max(remaining, _CONTROLLER_CLOSE_FLOOR_SECONDS))
        except Exception:
            logger.exception("RL controller close failed (isolated; continuing teardown)")
            return False
        return True

    async def _close_actors(self, deadline: float) -> bool:
        """Close every spawned actor, including partially started replicas.

        Consumers first: rollout workers, then the environment actor (so no
        new session can race its ``close_all_sessions`` sweep), then the
        generators, then the trainer. Each close gets the *remaining* budget;
        one that fails or times out is recorded and the remaining actors are
        still attempted.
        """

        all_closed = True

        async def close_one(role: str, actor: Any) -> None:
            nonlocal all_closed
            if actor is None:
                return
            now = asyncio.get_running_loop().time
            started = now()
            try:
                await _await_with_deadline(actor.close.call(), deadline)
            except TimeoutError:
                all_closed = False
                logger.error(
                    "RL actor close timed out (isolated; continuing teardown): role=%s actor=%r",
                    role,
                    actor,
                )
            except Exception:
                all_closed = False
                logger.exception("RL actor close failed (isolated; continuing teardown): role=%s", role)
            finally:
                if self._plan.enabled:
                    logger.info("RL actor close timing: role=%s elapsed_s=%.3f", role, now() - started)

        for i, actor in enumerate(self._rollout_actors):
            await close_one(f"rollout[{i}]", actor)
        await close_one("environment", self._environment_actor)
        # Replicas own separate vLLM servers. Finish the entire generator
        # phase before starting trainer close, but let servers drain together.
        await asyncio.gather(*(close_one(f"generator[{i}]", actor) for i, actor in enumerate(self._generator_actors)))
        await close_one("trainer", self._trainer_actor)
        return all_closed

    async def _close_async(self) -> bool:
        # Consumers first: rollout workers, then the environment actor, then
        # the generator, then the trainer. A failing or wedged actor close is
        # isolated so the remaining teardown always runs.
        confirmed = await self._teardown_async(self._config.resources.shutdown_timeout_seconds)
        self._controller = None
        self._rollout_actors, self._generator_actors = [], []
        self._environment_actor = None
        self._trainer_actor = None
        return confirmed


def build_runtime(config: RLConfig, hf_ckpt_path: str | None = None, **seams: Any) -> MonarchRuntime:
    """Build the real Monarch-backed RL runtime (the facade's default factory)."""
    return MonarchRuntime(config, hf_ckpt_path, **seams)
