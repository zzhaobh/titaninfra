"""Standalone RL trainer service (P2 synchronous Monarch RL MVP, plan Task 5).

``RLTrainerService`` owns the real training path for the synchronous controller:
it constructs a ``TrainingEngine`` on the pretrain model-spec path
(model spec / FSDP/EP/QK-Clip preserved, no root ``Trainer.train`` loop, no RL
dataloader, no external RL framework, no TorchStore), drives upstream ``Batcher``
(``rdma_min_tensor_bytes=None``: in-process microbatches) and the configured
policy loss (including fixed-budget Dr. GRPO and document-level GSPO), and publishes weights
through the official vLLM 0.33.1 trainer-side weight transfer
(``WeightTransferTrainerFactory.trainer_init`` + ``send_weights``) over a
:class:`KimiHFWeightSource`.

Public surface (contract pinned by ``tests/rl/test_trainer_service.py``):

* ``RLTrainerService(config, hf_ckpt_path, *, engine_factory, batcher_factory,
  weight_client_factory, transfer_factory, group_bridge)`` — the five factories
  are keyword-only seams for CPU fakes; the defaults are the real builders and
  import torch/torchtitan/vLLM lazily inside the function body.
* ``initialize()`` / ``train(groups, expected_version) -> int`` (thin wrapper)
  / ``train_with_metrics(groups, expected_version) -> TrainStepResult`` /
  ``publish_weights(version) -> WeightPublishReceipt`` / ``save_checkpoint()`` /
  ``resume_state()`` / ``release_unused_memory() -> Mapping[str, int | float]``
  (per-rank CUDA allocator-cache release with real before/after counters, for
  the co-located train -> vLLM-wake window; live model/optimizer/grad state
  is never touched) / ``close()`` (all async; ``close`` is idempotent).
  ``TrainStepResult`` is the frozen per-step manifest: ``policy_version`` plus
  a JSON-safe ``metrics`` dict of the real upstream signals (step loss,
  per-microbatch loss metrics under their original keys, grad norm, the LRs
  the step used, safely-readable batch statistics; non-finite values are
  ``None`` and listed under ``nonfinite_keys`` — never silently 0; keys with
  unknown aggregation keep per-microbatch values under
  ``per_microbatch_keys``).
* ``TrainerStateError`` (lifecycle), ``StaleVersionError`` (version guard).

Design invariants:

* Version discipline: the only version source of truth is
  ``engine.num_completed_steps`` (restored by ``load_checkpoint``). ``train``
  accepts one through ``num_prompts_per_step`` non-degenerate groups. A full
  batch uses the persistent in-process Batcher; a partial batch constructs an
  equivalent temporary Batcher whose prompt count is exactly the admitted
  group count. Thus no group or optimizer state is buffered across calls or
  checkpoints, while the actual group/token counts remain visible in metrics.
  A surplus would form another batch and be silently dropped, so it is rejected
  before forward. The version only after ``forward_backward`` + ``optim_step`` commit, and never
  checkpoints — the committed-barrier save is the owner's separate
  ``save_checkpoint(state, *, optimizer_updated=True)`` after the controller
  transaction (published, verified, probed) completes. It mirrors the joint
  state into the trainer checkpoint before the engine save, then rank 0
  atomically writes ``step-N/rl_state.json`` beside the step checkpoint
  (temp file + ``os.replace``); a vacuous step (``optimizer_updated=False``)
  updates only the mirrored state and sidecar, and at step 0 only the
  in-memory state. On restart, step N > 0 without a committed sidecar — or a
  sidecar disagreeing with the restored mirrored version — fails loudly
  instead of treating a candidate checkpoint as committed.
* Weight publish uses one official transaction per replica: each channel's
  transfer engine is built once (source fixed at ``trainer_init``, replayed per
  round by no-argument ``send_weights()``) and every trainer rank enters every
  channel in replica order — vLLM
  resolves the sender from ``init_info.rank`` (rank 0), non-sender ranks join
  the source's collectives, and the service never gates publish on
  ``rank == 0``. vLLM 0.33.1's NCCL engine finishes the round with a bare
  ``finish_weight_update()``; the service stages ``pending_weight_version``
  on the weight-sync client before each publish, the adapter forwards exactly
  that label and consumes it, and the receipt only exists after
  ``send_weights`` returns without raising.
* Explicit freeze: the RL service sets ``requires_grad_(False)`` at the
  model-build hook, before the upstream optimizer claims parameters (it skips
  ``requires_grad=False``). When model parts already exist at ``initialize``
  time they are frozen before ``engine.initialize`` instead. Each rule must
  match, with the standard vision roots treated as alternatives across model
  families. After ``engine.initialize`` the service
  re-reads requires_grad and asserts every vision/projector parameter of the
  actual training model (train-side FQNs such as ``vision_tower.*`` /
  ``projector.*``) stayed frozen — a nominally frozen but still training
  vision tower would silently break pinned-revision parity with the inference
  side. The real Kimi text-first recipe must list the vision/projector
  patterns (and ``vision_encoder`` where applicable) in ``freeze_params``.
* ``send_weights`` runs in ``asyncio.to_thread``: the official engine and its
  weight-sync client protocol are synchronous, so they never touch the actor's
  event loop, and the async titaninfra ``VLLMWeightClient`` is bridged by
  :class:`VLLMWeightSyncClientAdapter` which runs the inner coroutines on a
  private loop in that worker thread (calling it from a running loop is a loud
  error, never a silent cross-loop misuse).
* ``close()`` never destroys the process group: Monarch ``ProcMesh.stop`` owns
  PG teardown (same contract as the upstream torchtitan RL ``Trainer.close``).
* ``hf_ckpt_path`` is the resolved pinned snapshot: it doubles as the
  ``ExportScope.revision`` evidence (no separate revision field is invented)
  and as the source of ``expected_hf_keys`` (``model.safetensors.index.json``).

The RolloutGroup -> upstream TrainingSampleGroup conversion is owned by the
Task 2 module ``titaninfra.rl.training``: the service allocates a stable,
monotonically increasing ``group_index`` per ``group_id`` (first-sight
allocation, never a hash), consumes the advantages the controller attached to
every admitted group (one algorithm-dispatched computation per step —
batch-level for PPO, per-group for GRPO; a PPO group without them fails
loudly, a GRPO group without them keeps the legacy
:func:`advantages_for_groups` fallback), and packs each rollout
with :func:`rollout_to_training_sample` (``rollout_index`` = sibling order).
Custom bridges stay injectable through the ``group_bridge`` seam.

Actor-critic arm (``PPOConfig(advantage_estimator="gae")`` with a
:class:`~titaninfra.config.CriticConfig`): the same
``train_with_metrics`` transaction additionally runs, BEFORE the training
forward and inside the same version discipline, a no-grad
``engine.forward_values`` pre-pass over the exact microbatch objects the
training forward consumes, computes per-sample token-level GAE
(:func:`titaninfra.rl.algorithms.gae.compute_gae` with
``critic.gae_gamma``/``gae_lambda`` and the PPO-level
``normalize_advantage``/``advantage_epsilon``) and writes
advantages/returns/old_values back into the packed microbatches. The engine
is the :class:`ActorCriticTrainingEngine` (shared value head attached before
the optimizer/checkpointer exist), the loss is the
``ActorCriticChunkedLossWrapper`` composition (one backward, one optimizer
step, one combined grad clip), the batcher is the ``ActorCriticBatcher``,
groups carry NO scalar advantages (the batch estimator is bypassed; a gae
group arriving with attached advantages is a loud contract violation), the
value head is DCP ``ParamCheckpointType.NEW`` and never enters the HF/NCCL
weight source, and the step manifest gains ``critic/explained_variance``
computed from the real write-back arrays. Non-finite behavior values
(checked after the float32 cast), span corruption, empty streams and
BEHAVIOR-free samples fail loudly before the version advances.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import inspect
import json
import logging
import math
import os
import pickle
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TypedDict

from titaninfra.config import (
    CriticConfig,
    DisjointGPUConfig,
    DistMuonConfig,
    ModelConfig,
    MuonAdamWConfig,
    RLConfig,
    SyncConfig,
    TrainConfig,
)
from titaninfra.config._kernels import validate_rl_kernel_overrides
from titaninfra.config._pipeline import validate_pipeline_batch, validate_pipeline_stages, validate_rl_mesh
from titaninfra.config.rl import _validate_rl_vision_training
from titaninfra.config.schedule import resolve_schedule
from titaninfra.config.train import compile_freeze_patterns
from titaninfra.monitoring.resources import observed, phase
from titaninfra.planning.inputs import microbatch_token_capacity
from titaninfra.planning.ownership import RL_VISION_ROOTS, match_freeze_rules, resolve_parameter_ownership
from titaninfra.rl.diagnostics.train_metrics import (
    NONFINITE_KEYS_METRIC,
    PER_MICROBATCH_KEYS_METRIC,
    PRENORMALIZED_KEYS_METRIC,
    coerce_scalar,
    combine_microbatch_scalars,
    sum_token_count,
)
from titaninfra.rl.lineage import validate_stream_cursor
from titaninfra.rl.services.policy_age import (
    LOSS_TOKENS_BY_POLICY_AGE,
    policy_age_loss_tokens,
    sample_loss_tokens,
)
from titaninfra.rl.services.stream_training import StreamTrainingUpdate
from titaninfra.rl.task_pair import DIST_MUON_KEYS, dist_muon_binding
from titaninfra.rl.token_counts import single_objective_count
from titaninfra.rl.types import RolloutGroup
from titaninfra.utils.distributed import worker_world_size

if TYPE_CHECKING:
    from titaninfra.engine.train_step import TrainingEngine
    from titaninfra.planning.shapes import ShapeReport
    from titaninfra.rl.services.group_packing import PackedRankBatch
    from titaninfra.rl.weights.hf_source import ExportScope as HFExportScope
    from titaninfra.speculative.binding import DraftOptimizerBinding

__all__ = [
    "StaleVersionError",
    "RLTrainerService",
    "TrainerStateError",
    "TrainStepResult",
    "VLLMWeightSyncClientAdapter",
    "WeightPublishReceipt",
]

logger = logging.getLogger(__name__)

# Lazy-bound heavy names (rebound on first real use; tests monkeypatch these
# module attributes directly, so they must exist at import time).
KimiHFWeightSource: Any = None
ExportScope: Any = None
register_qk_clip_hook: Any = None

_LM_TRAINABLE_PREFIXES = ("language_model.",)
"""HF key prefixes the trainer exports (text-first P2 trains the LM only)."""

_VISION_FROZEN_PREFIXES = ("vision_tower.", "mm_projector.", "multi_modal_projector.")
"""HF key prefixes the inference side owns at the pinned revision."""


def _export_prefixes(family):
    if family == "inkling2_loop":
        return ("model.language_model.", "lm_head."), ("model.vision_tower.",)
    return _LM_TRAINABLE_PREFIXES, _VISION_FROZEN_PREFIXES


_TRAIN_SIDE_VISION_PREFIXES = tuple(f"{root}." for root in RL_VISION_ROOTS)
"""Train-side FQN prefixes of the frozen vision/multimodal subtrees, read from
the actual training model's ``named_parameters()`` — NOT the HF names. The
titaninfra ``kimi_vl`` family uses ``vision_tower.*``/``projector.*`` (bare
nn.Modules on the first pipeline stage); other flavors may use
``vision_encoder.*``. If none of these match a model, the freeze
configuration does not cover it and initialization fails loudly."""


def _explicit_freeze_targets(model_parts: Any, patterns: tuple[str, ...] | list[str]) -> list[tuple[str, Any]]:
    """Validate the complete RL policy (PP=1) before changing any gradient flags."""
    named = [(name, param) for part in model_parts for name, param in part.named_parameters()]
    try:
        hits = match_freeze_rules((name for name, _ in named), patterns, vision_roots=RL_VISION_ROOTS)
    except ValueError as exc:
        raise TrainerStateError(str(exc)) from exc
    selected = set().union(*hits.values())
    return [(name, param) for name, param in named if name in selected]


def _apply_explicit_freeze(model_parts: Any, patterns: tuple[str, ...] | list[str]) -> None:
    """Freeze an already materialized policy supplied by a custom engine."""
    for _, param in _explicit_freeze_targets(model_parts, patterns):
        param.requires_grad_(False)


def _assert_freeze_params_applied(engine: Any, patterns: tuple[str, ...] | list[str]) -> None:
    """Re-read requires_grad after engine.initialize: the freeze must stick.

    Guards custom engine factories that build model parts without honoring
    the freeze (the default factory freezes inside the engine at the
    model-build hook, before the optimizer is created).
    """
    targets = _explicit_freeze_targets(engine.model_parts, patterns)
    violators = [fqn for fqn, param in targets if param.requires_grad]
    if violators:
        raise TrainerStateError(
            "freeze_params patterns were configured but these parameters are "
            "still trainable after engine.initialize: " + ", ".join(sorted(violators))
        )


def _assert_frozen_vision_parameters(engine: Any) -> None:
    """Fail loudly unless every vision/projector training parameter is frozen.

    The P2 text-first phase freezes the vision tower and multimodal projector:
    nominally-frozen-but-still-training params would silently corrupt the
    pinned-revision parity with the inference side. Coverage is checked
    against the real training FQNs (e.g. ``projector.*`` has no HF-prefix
    equivalent), and a model with no matched vision parameters is a
    configuration gap, not a pass.
    """
    matched: list[str] = []
    violators: list[str] = []
    for model_part in engine.model_parts:
        for fqn, param in model_part.named_parameters():
            if fqn.startswith(_TRAIN_SIDE_VISION_PREFIXES):
                matched.append(fqn)
                if param.requires_grad:
                    violators.append(fqn)
    if violators:
        raise TrainerStateError(
            "vision/projector parameters are trainable but the RL text-first "
            "phase freezes them; wire the freeze (requires_grad=False) before "
            "training: " + ", ".join(sorted(violators))
        )
    if not matched:
        raise TrainerStateError(
            "no vision/projector parameters matched the frozen-scope train-side "
            f"prefixes {_TRAIN_SIDE_VISION_PREFIXES}; the freeze configuration "
            "does not cover this model — extend the FQN list explicitly"
        )


def _rl_vision_parameters(model_parts, options, freeze_patterns):
    from titaninfra.models.vision_training import VisionParameterLayout, resolve_vision_training

    parts = tuple(model_parts)
    if len(parts) != 1:
        raise TrainerStateError("RL vision freezing requires exactly one local native model part")
    (part,) = parts
    layout = getattr(part, "vision_parameter_layout", None)
    if not isinstance(layout, VisionParameterLayout):
        raise TrainerStateError("RL model must declare its vision_parameter_layout")
    parameters = tuple(part.named_parameters(remove_duplicate=False))
    try:
        plan = resolve_vision_training(options, layout=layout, named_parameters=parameters, stage="rl")
    except ValueError as exc:
        raise TrainerStateError(str(exc)) from exc
    if plan is None or not all(group.frozen for group in plan.groups):
        raise TrainerStateError("RL vision groups must remain fully frozen until publication is verified")
    named = dict(parameters)
    frozen = {name: named[name] for group in plan.groups for name in group.parameter_names}
    physical_ids = {id(parameter) for parameter in frozen.values()}
    if any(
        name.startswith(_TRAIN_SIDE_VISION_PREFIXES) and id(parameter) not in physical_ids
        for name, parameter in named.items()
    ):
        raise TrainerStateError("RL vision layout does not cover every actual vision parameter")
    regexes = compile_freeze_patterns(freeze_patterns)
    overlaps = [
        name
        for name, parameter in named.items()
        if id(parameter) in physical_ids and any(regex.search(name) for regex in regexes)
    ]
    if overlaps:
        raise TrainerStateError(f"train.freeze_params overlaps train.vision_training: {overlaps[0]}")
    return frozen


def _apply_rl_vision_freeze(model_parts, options, freeze_patterns):
    parts = tuple(model_parts)
    frozen = _rl_vision_parameters(parts, options, freeze_patterns)
    if freeze_patterns:
        # Validate language rules before committing the separate vision freeze.
        _explicit_freeze_targets(parts, freeze_patterns)
    for parameter in frozen.values():
        parameter.requires_grad_(False)


def _assert_rl_vision_freeze(engine, options, freeze_patterns, *, exclude_from_clip=False):
    frozen = _rl_vision_parameters(engine.model_parts, options, freeze_patterns)
    optim = engine.optim
    owned = {
        id(parameter)
        for optimizer in optim.optimizers
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    owned.update(id(parameter) for optimizer in optim.optimizers for parameter in optimizer.state)
    for name, parameter in frozen.items():
        if parameter.requires_grad or parameter.grad is not None or id(parameter) in owned:
            raise TrainerStateError(f"frozen RL vision parameter has gradient or optimizer ownership: {name}")
    physical_ids = {id(parameter) for parameter in frozen.values()}
    if exclude_from_clip:
        # The pinned Optim caches all model parameters, including those that
        # never enter optimizer groups. Keep the vision tensors off the
        # clipping input list for the explicit recipe.
        optim.parameters = [param for param in optim.parameters if id(param) not in physical_ids]
    if physical_ids.intersection(id(parameter) for parameter in optim.parameters):
        raise TrainerStateError("frozen RL vision parameter has clipping ownership")


class TrainerStateError(RuntimeError):
    """Raised on lifecycle violations (use before initialize, re-initialize, use after close)."""


class StaleVersionError(RuntimeError):
    """Raised when expected_version / publish version != the committed engine version."""


@dataclasses.dataclass(frozen=True, slots=True)
class WeightPublishReceipt:
    """Receipt for one committed weight publish.

    ``weight_version`` is the server-side label (``str(policy_version)``); it is
    only produced after the official ``send_weights`` (HTTP metadata + NCCL
    transfer + server-side ``finish_weight_update``) completed.

    ``ulp_metrics`` is the bounded publish-monitoring manifest the weight
    source sampled during the send passes (``None`` for sources without the
    monitoring seam): one-shot evidence, JSON-safe, computed on the publish
    path — never a second gather. With multiple replicas the same source is
    replayed once per channel; the receipt carries the first completed pass
    since the previous consume, so a same-weight replay cannot erase its delta.
    Evidence is consumed exactly once after every ``send_weights`` returned.
    """

    policy_version: int
    weight_version: str
    backend: str
    num_parameters: int
    sender_rank: int
    timings: Mapping[str, float]
    num_generators: int = 1
    ulp_metrics: Mapping[str, Any] | None = None
    channel_workers: tuple[dict[str, Any], ...] = ()
    """Rank-zero dense receiver identities and live NCCL coordinates."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class DraftPublishReceipt(WeightPublishReceipt):
    """Rank zero sends the immutable, attempt-local export identity to all generators."""

    draft_export: dict[str, Any]


@dataclasses.dataclass(frozen=True, slots=True)
class TrainStepResult:
    """Result of exactly one committed optimizer step.

    ``metrics`` is the per-step manifest: a flat, JSON-safe mapping of the
    real upstream signals (loss + per-microbatch loss metrics, grad norm, the
    LRs the step actually used, safely-readable batch statistics). Scalar
    tensors are python numbers; a non-finite value is ``None`` (never a
    silent 0) and its key is listed under ``"nonfinite_keys"``. Keys with no
    known aggregation rule keep their per-microbatch values as a list and are
    listed under ``"per_microbatch_keys"`` — never a fabricated global.
    Signals the engine/batcher cannot serve carry no fabricated keys. Built by
    ``RLTrainerService.train_with_metrics``.
    """

    policy_version: int
    metrics: Mapping[str, Any]
    lance_columns: tuple[dict, ...] | None = dataclasses.field(default=None, kw_only=True, repr=False)


class VLLMWeightSyncClientAdapter:
    """Bridge the official vLLM ``VLLMWeightSyncClient`` protocol onto the
    titaninfra weight client.

    Official protocol names (``init_weight_transfer_engine`` /
    ``start_weight_update`` / ``update_weights`` / ``finish_weight_update``)
    are synchronous: the NCCL engine drives them from ``send_weights``. The
    existing titaninfra ``VLLMWeightClient`` uses the shorter names
    (``init_transfer_engine`` / ``start_update`` / ``update_weights`` /
    ``finish_update``) and is async. This adapter maps names and drives an
    awaitable inner call on a fresh private loop, which is safe exactly when
    the caller runs outside an event loop (the service calls ``send_weights``
    via ``asyncio.to_thread``). Calling the adapter from a running loop raises
    a loud error instead of nesting loops.

    Version label: vLLM 0.33.1's NCCL engine ends its round with a bare
    ``finish_weight_update()`` — no label — so the server-side weight version
    would stay unwritten. ``RLTrainerService`` stages ``pending_weight_version``
    before every publish; a no-arg finish forwards exactly that staged label
    and consumes it, so a failed round or the next round never inherits a
    stale label. An explicit ``finish_weight_update(label)`` always wins.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.pending_weight_version: str | None = None

    def _dispatch(self, inner_name: str, *args: Any) -> Any:
        result = getattr(self._inner, inner_name)(*args)
        if not inspect.isawaitable(result):
            return result
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(result)
        # Loud cross-loop misuse error — and do not leak the coroutine we just
        # created (an un-awaited coroutine would surface as a RuntimeWarning).
        if inspect.iscoroutine(result):
            result.close()
        raise RuntimeError(
            f"VLLMWeightSyncClientAdapter.{inner_name} wraps an async client and must "
            "run outside a running event loop (the service drives send_weights "
            "through asyncio.to_thread); refusing to nest event loops"
        )

    def init_weight_transfer_engine(self, init_info: Mapping[str, Any]) -> Any:
        return self._dispatch("init_transfer_engine", init_info)

    def start_weight_update(self) -> Any:
        return self._dispatch("start_update")

    def update_weights(self, update_info: Any) -> Any:
        return self._dispatch("update_weights", update_info)

    def finish_weight_update(self, weight_version: str | None = None) -> Any:
        # Consume the staged label exactly once: a no-arg finish (the vLLM
        # 0.33.1 NCCL engine behavior) forwards the pending version; whatever
        # happens next round starts clean.
        if weight_version is None:
            weight_version = self.pending_weight_version
        self.pending_weight_version = None
        return self._dispatch("finish_update", weight_version)


class _MirroredState:
    """Checkpoint state mirrored into the trainer checkpoint (upstream parity).

    ``value`` is replaced by the service before each checkpoint save (the
    controller-owned committed-barrier state); ``loaded`` holds the value
    restored by the checkpointer so the run can retrieve it after startup.
    Separate fields prevent a fresh value from being mistaken for restored
    state.
    """

    def __init__(self) -> None:
        self.value: Any = None
        self.loaded: Any = None

    def state_dict(self) -> dict[str, bytes]:
        return {"state": pickle.dumps(self.value)}

    def load_state_dict(self, state_dict: dict[str, bytes]) -> None:
        self.loaded = pickle.loads(state_dict["state"])


_COMMITTED_STATE_SCHEMA_VERSION = 1
_SIDECAR_NAME = "rl_state.json"


def _zero_joint_state() -> dict[str, Any]:
    """The joint committed-barrier state of a fresh run (engine at step 0)."""
    return {
        "schema_version": _COMMITTED_STATE_SCHEMA_VERSION,
        "state": "committed",
        "policy_version": 0,
        "data_cursor": 0,
        "step_serial": 0,
        "totals": {"accepted": 0, "excluded": 0, "pending": 0},
    }


def _validate_joint_state_shape(state: Mapping[str, Any]) -> None:
    """The committed-barrier payload contract shared by save and restore."""
    problems: list[str] = []
    validate_stream_cursor(state)
    if state.get("schema_version") != _COMMITTED_STATE_SCHEMA_VERSION:
        problems.append(
            f"schema_version must be {_COMMITTED_STATE_SCHEMA_VERSION}, got {state.get('schema_version')!r}"
        )
    if state.get("state") != "committed":
        problems.append(f"state must be 'committed', got {state.get('state')!r}")
    for key in ("policy_version", "data_cursor", "step_serial"):
        value = state.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            problems.append(f"{key} must be a non-negative integer, got {value!r}")
    if not isinstance(state.get("totals"), Mapping):
        problems.append(f"totals must be a mapping, got {state.get('totals')!r}")
    if "logging_lineage" in state:
        try:
            from titaninfra.rl.lineage import validate_logging_lineage

            validate_logging_lineage(state["logging_lineage"])
        except ValueError as error:
            problems.append(str(error))
    if problems:
        raise ValueError("invalid committed-barrier state: " + "; ".join(problems))


_PUBLICATION_FIELDS = ("weight_receipt", "weight_verification")


def _check_publication(
    state: Mapping[str, Any], reference: Mapping[str, Any], version: int
) -> None:
    # Native DCP tuples become lists in JSON. Compare the whole publish,
    # including worker identities and every replica's verification.
    for field in _PUBLICATION_FIELDS:
        record = state.get(field)
        if (
            not isinstance(record, dict)
            or type(record.get("policy_version")) is not int
            or record["policy_version"] != version
            or record.get("weight_version") != str(version)
            or (
                state is not reference
                and json.dumps(record, sort_keys=True) != json.dumps(reference.get(field), sort_keys=True)
            )
        ):
            raise TrainerStateError(f"publication {field} disagrees with the committed checkpoint")


_CANDIDATE_KEY = "candidate_sampling"


class _CandidateSampling(TypedDict):
    num_prompts_per_step: int
    max_candidate_groups: int
    group_size: int
    rollout_workers: int
    rollout_seed: int
    generator_seed: int | None


def _candidate_sampling(config: RLConfig) -> _CandidateSampling | None:
    """Fields that determine refill bounds and logical training request IDs."""
    algorithm = getattr(config, "algorithm", None)
    limit = getattr(algorithm, "max_candidate_groups", None)
    if limit is None:
        return None
    return {
        "num_prompts_per_step": algorithm.num_prompts_per_step,
        "max_candidate_groups": limit,
        "group_size": algorithm.group_size,
        "rollout_workers": config.resources.rollout_workers,
        "rollout_seed": config.rollout.seed,
        "generator_seed": config.generator.seed,
    }


def _check_candidate_binding(expected: _CandidateSampling | None, state: Mapping[str, Any]) -> None:
    if "consecutive_empty" in state:
        raise TrainerStateError("consecutive_empty is derived at restore and cannot be checkpointed")
    if expected is None and _CANDIDATE_KEY not in state:
        return
    saved = state.get(_CANDIDATE_KEY)
    if (
        expected is None or not isinstance(saved, dict) or saved != expected
        or any(type(saved[key]) is not type(value) for key, value in expected.items())
    ):
        raise TrainerStateError("candidate_sampling budget or request topology differs from the checkpoint")


def _check_candidate_commit(
    sampling: _CandidateSampling, state: Mapping[str, Any], previous: Mapping[str, Any] | None, *, updated: bool
) -> None:
    # Every logical commit reaches the service, even between physical DCP saves.
    if previous is None:
        raise TrainerStateError("candidate_sampling requires the previous committed cursor")
    _check_candidate_binding(sampling, previous)
    target = sampling["num_prompts_per_step"]
    consumed = state["data_cursor"] - previous["data_cursor"]
    accepted = state["totals"].get("accepted")
    if type(accepted) is not int:
        raise TrainerStateError("candidate_sampling requires an integer accepted count")
    admitted = accepted - previous["totals"]["accepted"]
    # A trainable GRPO group needs at least two valid siblings to have nonzero variance.
    minimum, maximum = (2, target * sampling["group_size"]) if updated else (0, 0)
    if (
        state["step_serial"] != previous["step_serial"] + 1
        or state["policy_version"] != previous["policy_version"] + int(updated)
        or not target <= consumed <= sampling["max_candidate_groups"]
        or not minimum <= admitted <= maximum
    ):
        raise TrainerStateError("candidate_sampling cursor, serial or admission disagrees with the previous commit")


def _sync_cursor_snapshot(state: Mapping[str, Any]) -> dict[str, Any]:
    result = {
        **{key: state[key] for key in ("schema_version", "state", "policy_version", "data_cursor", "step_serial")},
        "totals": dict(state["totals"]),
    }
    if _CANDIDATE_KEY in state:
        result[_CANDIDATE_KEY] = dict(state[_CANDIDATE_KEY])
    return result


def _check_plain_sync_cursor(
    config: RLConfig, sidecar: Mapping[str, Any], mirrored: Mapping[str, Any], *, physical_step: int
) -> None:
    """Bind the mutable synchronous cursor to the physical optimizer checkpoint.

    Only an empty draw can advance the cursor without rewriting DCP. Do not
    impose an absolute cursor origin on historical fixed-width streams.
    Bounded refill starts at zero and accounts for every raw sibling.
    """
    try:
        _validate_joint_state_shape(mirrored)
        _validate_joint_state_shape(sidecar)
    except ValueError as exc:
        raise TrainerStateError(f"invalid synchronous checkpoint mirror: {exc}") from exc
    totals_keys = {"accepted", "excluded", "pending"}
    sampling = _candidate_sampling(config)
    prompts = config.algorithm.num_prompts_per_step
    siblings = config.algorithm.group_size
    for state in (sidecar, mirrored):
        if state["policy_version"] != physical_step:
            raise TrainerStateError("synchronous checkpoint policy version disagrees with the physical engine step")
        totals = state["totals"]
        if set(totals) != totals_keys or any(type(value) is not int or value < 0 for value in totals.values()):
            raise TrainerStateError("invalid synchronous checkpoint admission totals")
        if totals["pending"]:
            raise TrainerStateError("synchronous checkpoint cannot retain pending samples")
        _check_candidate_binding(sampling, state)
        if sampling is not None:
            limit = sampling["max_candidate_groups"]
            serial, cursor = state["step_serial"], state["data_cursor"]
            # A physical update cannot follow a depleted stream. Every
            # empty draw before it therefore used its full candidate budget.
            minimum = serial * prompts
            if state is mirrored:
                minimum += (serial - physical_step) * (limit - prompts)
            if (
                serial < physical_step
                or not minimum <= cursor <= serial * limit
                or not 2 * physical_step <= totals["accepted"] <= physical_step * prompts * siblings
                or (siblings == 2 and totals["accepted"] % 2 != 0)
                or totals["accepted"] + totals["excluded"] != cursor * siblings
            ):
                raise TrainerStateError("candidate_sampling serial, cursor or sibling totals are inconsistent")
    if not _matches_empty_draws(config, sidecar, mirrored):
        raise TrainerStateError("synchronous checkpoint cursor, serial or totals disagree with the committed DCP")


def _matches_empty_draws(config: RLConfig, sidecar: Mapping[str, Any], mirrored: Mapping[str, Any]) -> bool:
    extra = sidecar["step_serial"] - mirrored["step_serial"]
    consumed = sidecar["data_cursor"] - mirrored["data_cursor"]
    prompts = config.algorithm.num_prompts_per_step
    limit = getattr(config.algorithm, "max_candidate_groups", None)
    if limit is not None and extra > 0:
        # All-empty draws request the full refill. Only the final one may
        # consume less at end of stream, and its first draw is still complete.
        valid = (extra - 1) * limit + prompts <= consumed <= extra * limit
    else:
        valid = consumed == extra * prompts
    totals = dict(mirrored["totals"])
    totals["excluded"] += consumed * config.algorithm.group_size
    return extra >= 0 and valid and not totals["pending"] and sidecar["totals"] == totals


_FLEX_DYNAMIC_KEY = "deterministic_flex_dynamic"
_PRE_W2_KEY = "inkling2_pre_w2"


def _check_checkpoint_opt_in(config: RLConfig, state: Mapping[str, Any], key: str) -> None:
    enabled = getattr(config, key, False) is True
    matches = state.get(key) is True if enabled else key not in state
    if not matches:
        raise TrainerStateError(f"{key} differs from the checkpoint")


def _check_flex_dynamic(config: RLConfig, state: Mapping[str, Any]) -> None:
    _check_checkpoint_opt_in(config, state, _FLEX_DYNAMIC_KEY)


def _check_bound_optimizer(expected: Mapping[str, Any], state: Mapping[str, Any]) -> None:
    for key in DIST_MUON_KEYS:
        if (key in state) != (key in expected) or state.get(key) != expected.get(key):
            raise TrainerStateError(f"{key} differs from the checkpoint")


def _check_opt_in_on_disk(config: RLConfig, sidecar: Path, key: str, *, bind_optimizer: bool = False) -> None:
    # Verify the optimizer in the same read as the existing opt-in flag.
    optimizer = dist_muon_binding(config) if bind_optimizer else {}
    required = key if getattr(config, key, False) is True else None
    if optimizer and required is None:
        required = next(iter(optimizer))
    if not sidecar.is_file():
        if required and (sidecar.parent / ".metadata").is_file():
            raise TrainerStateError(f"cannot verify {required} without its sidecar")
        return
    try:
        state = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if required:
            raise TrainerStateError(f"cannot verify {required} from the checkpoint") from exc
        return  # Preserve the legacy malformed-sidecar error path.
    if isinstance(state, dict):
        _check_checkpoint_opt_in(config, state, key)
        if bind_optimizer:
            _check_bound_optimizer(optimizer, state)
    elif required:
        raise TrainerStateError(f"cannot verify {required} from the checkpoint")


def _check_flex_dynamic_on_disk(config: RLConfig, sidecar: Path) -> None:
    _check_opt_in_on_disk(config, sidecar, _FLEX_DYNAMIC_KEY)


def _check_pre_w2_initial_load(config, setup):
    """An explicit raw DCP load cannot substitute for committed RL continuation."""
    enabled = getattr(config, _PRE_W2_KEY, False) is True
    path = setup.initial_load_path
    if not path or setup.initial_load_in_hf:
        return
    if enabled:
        raise TrainerStateError(f"{_PRE_W2_KEY} requires HF initialization or a committed RL checkpoint")
    # Model-only transfer deliberately creates a new training state. Preserve
    # that path and reject silent full-state imports of a bound pre-W2 DCP.
    if config.train.initial_load_model_only is not True:
        sidecar = Path(path) / _SIDECAR_NAME
        _check_opt_in_on_disk(config, sidecar, _PRE_W2_KEY, bind_optimizer=True)


def _optimizer_bindings(config: RLConfig) -> dict[str, Any]:
    """Omit disabled controls so old sidecars and mirrored DCP records stay valid."""
    train = getattr(config, "train", None)
    optimizer = getattr(train, "optimizer", None)
    vision = getattr(train, "vision_training", None)
    bindings = dist_muon_binding(config)
    if isinstance(optimizer, (MuonAdamWConfig, DistMuonConfig)):
        mode = optimizer.muon_ns_inductor_deterministic
        if mode is not None:
            bindings["muon_ns_inductor_deterministic"] = mode
    if vision is not None:
        bindings["vision_training"] = vision.model_dump(mode="json")
    return bindings


def _check_training_determinism(config: RLConfig, *records: Mapping[str, Any]) -> None:
    """Refuse a silent change of the seed, compiler, optimizer or vision configuration across DCP."""
    key = "deterministic_training_seed"
    expected = _optimizer_bindings(config)
    for state in records:
        _check_flex_dynamic(config, state)
        _check_checkpoint_opt_in(config, state, _PRE_W2_KEY)
        _check_bound_optimizer(expected, state)
        for option in ("muon_ns_inductor_deterministic", "vision_training"):
            if (option in state) != (option in expected) or (
                option in expected
                and json.dumps(state[option], sort_keys=True) != json.dumps(expected[option], sort_keys=True)
            ):
                raise TrainerStateError(f"{option} differs from the checkpoint")
        if config.deterministic_training:
            if type(state.get(key)) is not int or state[key] != config.train.seed:
                raise TrainerStateError("deterministic training seed differs from the checkpoint")
        elif key in state:
            raise TrainerStateError("checkpoint requires deterministic training")


_RENDERER_EFFORT_KEY = "renderer_effort"


def _checkpoint_renderer_effort(config: RLConfig) -> dict[str, Any] | None:
    renderer = getattr(config, "renderer", None)
    if getattr(renderer, "family", None) != "inkling2_loop" or getattr(
        getattr(config, "generator", None), "image_inputs", False
    ):
        return None
    level = renderer.reasoning_effort
    # The native Inkling encoder uses 0.9 when no intent was supplied.
    return {"family": renderer.family, "effort": 0.9 if level is None else float(level)}


def _check_checkpoint_renderer_effort(
    config: RLConfig, state: Mapping[str, Any], source: str, *, allow_legacy: bool = False
) -> None:
    expected = _checkpoint_renderer_effort(config)
    if _RENDERER_EFFORT_KEY not in state:
        if expected is None:
            return
        # Only known historical defaults have a compatibility path. An
        # explicit minimum of zero needs a checkpoint that actually binds it.
        if allow_legacy and (expected["effort"] == 0.1 or config.renderer.reasoning_effort is None):
            return
    elif expected is not None:
        value = state[_RENDERER_EFFORT_KEY]
        if (
            isinstance(value, dict)
            and value.keys() == expected.keys()
            and value["family"] == expected["family"]
            and type(value["effort"]) is float
            and value["effort"] == expected["effort"]
        ):
            return
    raise TrainerStateError(f"renderer_effort differs from {source}")


def _check_renderer_effort_on_disk(config: RLConfig, sidecar: Path) -> bool:
    if not sidecar.is_file():
        if (sidecar.parent / ".metadata").is_file():
            raise TrainerStateError("cannot verify renderer_effort without the committed checkpoint sidecar")
        return False
    try:
        state = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainerStateError("cannot verify renderer_effort in the committed checkpoint sidecar") from exc
    if not isinstance(state, dict):
        raise TrainerStateError("cannot verify renderer_effort in the committed checkpoint sidecar")
    _check_checkpoint_renderer_effort(config, state, "existing checkpoint sidecar", allow_legacy=True)
    return _RENDERER_EFFORT_KEY in state


_LENGTH_PENALTY_KEY = "length_penalty"
_HF_EXPORT_DTYPES_KEY = "match_inkling2_hf_export_dtypes"


def _match_hf_export_dtypes(config: RLConfig) -> bool:
    return getattr(getattr(config, "weights", None), _HF_EXPORT_DTYPES_KEY, False) is True


def _check_checkpoint_hf_export_dtypes(
    enabled: bool, state: Mapping[str, Any], source: str
) -> None:
    valid = state.get(_HF_EXPORT_DTYPES_KEY) is True if enabled else _HF_EXPORT_DTYPES_KEY not in state
    if not valid:
        raise TrainerStateError(f"{_HF_EXPORT_DTYPES_KEY} differs from {source}")


def _check_hf_export_dtypes_on_disk(sidecar: Path, enabled: bool) -> None:
    if not sidecar.is_file():
        if enabled and (sidecar.parent / ".metadata").is_file():
            raise TrainerStateError(f"cannot verify {_HF_EXPORT_DTYPES_KEY} without its sidecar")
        return
    try:
        state = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if enabled:
            raise TrainerStateError(f"cannot verify existing checkpoint {_HF_EXPORT_DTYPES_KEY}") from exc
        return
    if isinstance(state, dict):
        _check_checkpoint_hf_export_dtypes(enabled, state, "existing checkpoint sidecar")
    elif enabled:
        raise TrainerStateError(f"cannot verify existing checkpoint {_HF_EXPORT_DTYPES_KEY}")


def _checkpoint_length_penalty(config: RLConfig) -> dict[str, Any] | None:
    penalty = getattr(getattr(config, "algorithm", None), "length_penalty", None)
    return penalty.model_dump(mode="json") if penalty is not None else None


def _check_checkpoint_length_penalty(
    expected: dict[str, Any] | None, state: Mapping[str, Any], source: str
) -> None:
    present = _LENGTH_PENALTY_KEY in state
    if not present and expected is None:
        return
    if present and expected is not None and isinstance(value := state[_LENGTH_PENALTY_KEY], dict):
        # Preserve numeric types as well as values, including integer versus
        # boolean fields and omitted default parameters.
        if value.keys() == expected.keys() and all(
            type(value[key]) is type(option) and value[key] == option for key, option in expected.items()
        ):
            return
    raise TrainerStateError(f"length_penalty differs from {source}")


def _check_sampling_rewrite(
    sidecar: Path, expected: dict[str, Any] | None, sampling: _CandidateSampling | None
) -> None:
    field = _CANDIDATE_KEY if sampling is not None else _LENGTH_PENALTY_KEY
    if not sidecar.is_file():
        if (expected is not None or sampling is not None) and (sidecar.parent / ".metadata").is_file():
            raise TrainerStateError(f"cannot verify {field} before rewriting a checkpoint without its sidecar")
        return
    try:
        previous = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if expected is not None or sampling is not None:
            raise TrainerStateError(f"cannot verify existing checkpoint {field}") from exc
        return
    if isinstance(previous, dict):
        _check_checkpoint_length_penalty(expected, previous, "existing checkpoint sidecar")
        _check_candidate_binding(sampling, previous)
    elif expected is not None or sampling is not None:
        raise TrainerStateError(f"cannot verify existing checkpoint {field}")


def _engine_load_step(selected: int | None, resume_from: str | None, fallback: int) -> int:
    """Keep explicit step zero distinct from the bound fresh-start sentinel."""
    if selected is None or (selected == 0 and not resume_from):
        return fallback
    return selected


def _checkpoint_root(config: RLConfig) -> Path:
    """Resolve the checkpoint root the committed sidecar lives under.

    A relative ``train.ckpt_subdir`` resolves against ``train.dump_folder``
    (the engine's CheckpointManager folder layout); an absolute path is used
    unchanged.
    """
    if getattr(config.train, "resume_from", None) and not getattr(config.train.logging, "save_weights", True):
        from titaninfra.utils.resume import read_only_checkpoint_root

        return Path(read_only_checkpoint_root(config.train.resume_from))
    ckpt_subdir = Path(config.train.ckpt_subdir)
    if ckpt_subdir.is_absolute():
        return ckpt_subdir
    return Path(config.train.dump_folder) / ckpt_subdir


def _write_sidecar_atomically(path: Path, payload: Mapping[str, Any]) -> None:
    """Write the sidecar via a same-directory temp file + os.replace.

    The destination directory must already exist (the engine's step-N
    checkpoint created it); any write failure propagates unchanged.
    """
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f"{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_name = handle.name
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def _hf_source_classes() -> tuple[Any, Any]:
    global KimiHFWeightSource, ExportScope
    if KimiHFWeightSource is None:
        from titaninfra.rl.weights.hf_source import KimiHFWeightSource as _source

        KimiHFWeightSource = _source
    if ExportScope is None:
        from titaninfra.rl.weights.hf_source import ExportScope as _export_scope

        ExportScope = _export_scope
    return KimiHFWeightSource, ExportScope


def _qk_clip_hook() -> Any:
    global register_qk_clip_hook
    if register_qk_clip_hook is None:
        from titaninfra.optimizers.qk_clip import (
            register_qk_clip_hook as _register,
        )

        register_qk_clip_hook = _register
    return register_qk_clip_hook


async def _checkpoint_io(operation: Callable[[], Any]) -> Any:
    """Keep the actor responsive without letting teardown race a checkpoint worker."""
    task = asyncio.create_task(asyncio.to_thread(operation))
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as error:
            # Cancellation cannot stop a running writer. Drain it before the
            # caller restores the interval, commits a sidecar or closes the PG.
            cancelled = error
    result = task.result()
    if cancelled is not None:
        raise cancelled
    return result


def _trainer_rank() -> int:
    """This trainer process's rank (explicit, per the vLLM 0.33.1 contract)."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def _require_engine(engine: TrainingEngine | None) -> TrainingEngine:
    """Only operations that touch model state need a bound engine."""
    if engine is None:
        raise TrainerStateError("trainer engine is not initialized")
    return engine


def _dp_degree(engine: Any) -> int:
    context = engine.parallelism_context
    get_mesh = getattr(context, "get_optional_mesh", None)
    if callable(get_mesh):
        mesh = get_mesh("dp")
        if mesh is not None:
            return mesh.size()
    return int(getattr(context, "dp_size", 1))


def _dp_rank(engine: Any) -> int:
    """Local data-parallel rank of this engine (0 when dp is disabled).

    Mirrors the upstream controller, which slices each trainer rank's column
    out of the batcher's ``[group][microbatch][dp_rank]`` grid.
    """
    context = engine.parallelism_context
    if not bool(getattr(context, "dp_enabled", True)):
        return 0
    get_mesh = getattr(context, "get_optional_mesh", None)
    if callable(get_mesh):
        mesh = get_mesh("dp")
        if mesh is not None:
            return int(mesh.get_local_rank())
    return int(getattr(context, "dp_rank", 0))


def _spread_sparse_row(row: Sequence[Any], *, dp_shard: int) -> Sequence[Any]:
    """Share a one-sided GRPO row between two HSDP replicas, preserving shard coordinates."""
    if dp_shard < 2 or len(row) != 2 * dp_shard:
        return row
    # The upstream cost model counts padding attention. Pure padding can
    # therefore occupy a whole replica before any short documents are placed.
    counts = [int(single_objective_count(leaf.loss_token_counts, "loss_token_counts")) for leaf in row]
    active = [i for i, count in enumerate(counts) if count]
    if len(active) < 2 or active[0] // dp_shard != active[-1] // dp_shard:
        return row
    offset = dp_shard if active[0] < dp_shard else -dp_shard
    empty = row[dp_shard:] if offset > 0 else row[:dp_shard]
    if any(int(single_objective_count(leaf.routing_token_counts, "routing_token_counts")) for leaf in empty):
        return row  # Unsupervised real inputs are not padding.
    placed = list(row)
    kept = moved = 0
    for i in sorted(active, key=counts.__getitem__, reverse=True):
        if moved < kept:
            placed[i], placed[i + offset] = placed[i + offset], placed[i]
            moved += counts[i]
        else:
            kept += counts[i]
    return placed


def _expected_hf_keys(hf_ckpt_path: str) -> tuple[str, ...]:
    index_path = Path(hf_ckpt_path) / "model.safetensors.index.json"
    if not index_path.is_file():
        raise TrainerStateError(
            f"HF checkpoint index not found at {index_path}; the pinned snapshot "
            "must provide model.safetensors.index.json for the export scope check"
        )
    data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict) or not all(isinstance(k, str) for k in weight_map):
        raise TrainerStateError(f"invalid weight_map in {index_path}")
    return tuple(weight_map.keys())


def _pad_id_from_assets(hf_assets_path: str) -> int:
    """Resolve the batcher pad id from the pinned HF snapshot (upstream uses
    ``tokenizer.eos_id``); the RL service has no tokenizer, so it reads the
    eos token id from generation/config JSON."""
    for name in ("generation_config.json", "config.json"):
        candidate = Path(hf_assets_path) / name
        if not candidate.is_file():
            continue
        data = json.loads(candidate.read_text(encoding="utf-8"))
        eos = data.get("eos_token_id")
        if isinstance(eos, bool):
            continue
        if isinstance(eos, int):
            return eos
        if isinstance(eos, list) and eos and all(isinstance(t, int) and not isinstance(t, bool) for t in eos):
            return eos[0]
    raise TrainerStateError(
        f"could not resolve eos/pad token id from {hf_assets_path}; "
        "generation_config.json or config.json must carry eos_token_id"
    )


def _get_local_device() -> Any:
    from torchtitan.tools.utils import get_local_device

    return get_local_device()


def _release_unused_cuda_memory() -> Mapping[str, int]:
    """Release this rank's unused CUDA allocator cache and report real counters.

    Synchronous on purpose: the service drives it through
    ``asyncio.to_thread`` so the actor event loop is never blocked, and the
    before/after counters are read in the same thread as the release. torch is
    imported lazily so this module still imports on a CPU-only host; there the
    CUDA counters truthfully read zero — real values, never fabricated. The
    release returns only reserved-but-unused allocator blocks: model, master
    weights, optimizer state and gradients are live tensors and stay exactly
    where they are, so the live-tensor memory floor does not move.
    """
    import torch

    device = _get_local_device() if torch.cuda.is_available() else None
    context = torch.cuda.device(device) if device is not None else contextlib.nullcontext()
    with context:
        allocated_before = int(torch.cuda.memory_allocated(device))
        reserved_before = int(torch.cuda.memory_reserved(device))
        torch.cuda.empty_cache()
        allocated_after = int(torch.cuda.memory_allocated(device))
        reserved_after = int(torch.cuda.memory_reserved(device))
    return {
        "allocated_before": allocated_before,
        "reserved_before": reserved_before,
        "allocated_after": allocated_after,
        "reserved_after": reserved_after,
        "released_reserved": reserved_before - reserved_after,
    }


def _check_trainer_cache(free_fraction: float) -> dict[str, int | float]:
    """Sample this rank once at the configured training boundary."""
    import torch

    started = time.monotonic()
    device = _get_local_device()
    free, total = torch.cuda.mem_get_info(device)
    if total <= 0 or not 0 <= free <= total:
        raise TrainerStateError("Invalid device memory counters before cache check")
    triggered = free / total < free_fraction
    released = 0
    details = {}
    if triggered:
        counters = _release_unused_cuda_memory()
        released = counters["released_reserved"]
        # Driver-wide headroom can move independently of this process's allocator.
        free_after, total_after = torch.cuda.mem_get_info(device)
        if total_after != total or not 0 <= free_after <= total:
            raise TrainerStateError("Invalid device memory counters after cache release")
        details = {
            f"memory/cache_{key}_bytes": counters[key]
            for key in ("allocated_before", "allocated_after", "reserved_before", "reserved_after")
        }
        details["memory/cache_device_free_after_bytes"] = free_after
    return {
        **details,
        "memory/cache_device_free_bytes": free,
        "memory/cache_device_total_bytes": total,
        "memory/cache_release_triggered": int(triggered),
        "memory/cache_released_reserved_bytes": released,
        "memory/cache_check_seconds": time.monotonic() - started,
    }


@contextlib.contextmanager
def _tail_cache_guard(engine, threshold, version, microbatch_count, metrics):
    """Release only unused blocks before the last root forward of a warm update.

    The final backward can overlap accumulated gradients and HSDP reduction.
    Register before the root FSDP pre-hook. Never fire on child recomputation.
    """
    if threshold is None or version == 0 or microbatch_count < 2:
        yield
        return
    if len(engine.model_parts) != 1:
        raise TrainerStateError("tail cache check requires one non-pipeline model part")
    seen = 0

    def check_last(module, args):
        nonlocal seen
        seen += 1
        if seen == microbatch_count:
            values = _check_trainer_cache(threshold)
            metrics.update({key.replace("memory/cache_", "memory/tail_cache_"): value for key, value in values.items()})
            metrics["memory/tail_cache_microbatch"] = seen

    with engine.model_parts[0].register_forward_pre_hook(check_last, prepend=True):
        yield
    if seen != microbatch_count:
        raise TrainerStateError(f"tail cache microbatch count mismatch: expected {microbatch_count}, observed {seen}")


def _build_gae_rng_state() -> Any:
    """RNG continuity for the actor-critic arm through the existing
    extra-state checkpoint channel.

    The upstream engine train state persists only ``step``/``ntokens_seen``,
    so without this record a resume would silently restart the global torch
    RNG from the init seed. The state rides the SAME ``extra_states``
    mechanism as the mirrored joint state (no new control plane, no DCP
    schema change for the critic-free arms): ``state_dict`` snapshots the
    CPU RNG (and every CUDA device RNG when available) as plain tensors,
    ``load_state_dict`` restores them. Registered only for the gae arm.
    """
    import torch
    from torch.distributed.checkpoint.stateful import Stateful

    class _GaeRngState(Stateful):
        def state_dict(self) -> dict[str, Any]:
            state: dict[str, Any] = {"cpu": torch.get_rng_state(), "num_cuda": 0}
            if torch.cuda.is_available():
                cuda_states = torch.cuda.get_rng_state_all()
                state["num_cuda"] = len(cuda_states)
                for index, item in enumerate(cuda_states):
                    state[f"cuda.{index}"] = item
            return state

        def load_state_dict(self, state_dict: dict[str, Any]) -> None:
            torch.set_rng_state(state_dict["cpu"])
            num_cuda = int(state_dict.get("num_cuda", 0))
            if num_cuda and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(
                    [state_dict[f"cuda.{index}"] for index in range(num_cuda)]
                )

    return _GaeRngState()


def _gae_critic(algorithm: Any) -> CriticConfig | None:
    """The ``CriticConfig`` of the actor-critic arm, else ``None``.

    ``PPOConfig``'s pairing validator guarantees the critic is present exactly
    when ``advantage_estimator == "gae"``; every other arm (GRPO, batch_mean
    PPO) returns ``None`` and keeps the legacy wiring byte-identical.
    """
    from titaninfra.config import PPOConfig

    if isinstance(algorithm, PPOConfig) and algorithm.advantage_estimator == "gae":
        return algorithm.critic
    return None


def _build_training_sample_group(
    group: RolloutGroup,
    algorithm: Any,
    group_index: int,
    *,
    record_response_origins: bool = False,
    collect_block_ids: bool = True,
) -> Any:
    """Convert one admitted rollout group into the upstream ``TrainingSampleGroup``.

    Advantages are the ones the controller attached to the admitted group
    (one algorithm-dispatched computation per step — batch-level for PPO,
    per-group for GRPO and DAPO); when ``group.advantages`` is present those exact
    values are consumed and never recomputed. A PPO group without attached
    advantages is missing the batch-level evidence and fails loudly — a
    group-local recomputation would silently change the estimator — while a
    GRPO group without length exclusions keeps the legacy
    :func:`advantages_for_groups` fallback. Both arms pack only candidate slots,
    preserving their original indices. Each rollout is packed by the Task 2
    :func:`rollout_to_training_sample` with the service-allocated stable
    ``group_index`` (never a hash) and the sibling ``rollout_index``. A GRPO
    group without advantage signal (zero variance or non-finite reward)
    yields an empty, metric-free group — the batcher rides it along without
    trainable samples, matching upstream semantics.

    The actor-critic (gae) arm packs :func:`rollout_to_actor_critic_training_sample`
    instead: token-level GAE advantages land in the trainer's value pre-pass
    write-back, so the samples carry the episode reward/terminated flags and
    zero-filled returns/old_values — and NO scalar advantages. A gae group
    arriving with attached scalar advantages is a loud contract violation
    (the controller never attaches them; consuming them would silently
    resurrect the batch estimator the arm replaces).
    """
    from torchtitan.rl.trainer.training_sample_builder import TrainingSampleGroup

    from titaninfra.config import DAPOConfig, PPOConfig
    from titaninfra.rl.algorithms import advantages_for_groups
    from titaninfra.rl.training import (
        rollout_to_actor_critic_training_sample,
        rollout_to_training_documents,
    )

    if _gae_critic(algorithm) is not None:
        if group.advantages is not None:
            raise ValueError(
                "actor-critic (gae) training groups must not carry scalar "
                "batch advantages: token-level GAE replaces the batch "
                f"estimator, and group {group.group_id!r} arrived with "
                "attached advantages"
            )
        samples = [
            rollout_to_actor_critic_training_sample(
                group.rollouts[index], group_index=group_index, rollout_index=index
            )
            for index in group.candidate_indices
        ]
        return TrainingSampleGroup(group_id=group_index, training_samples=samples, metrics=[])

    advantages = group.advantages
    if advantages is None:
        if isinstance(algorithm, DAPOConfig):
            raise ValueError(
                "DAPO training groups must carry advantages attached by the controller; "
                f"group {group.group_id!r} has none"
            )
        if isinstance(algorithm, PPOConfig):
            raise ValueError(
                "PPO training groups must carry the batch-level advantages "
                "attached by the controller (RolloutGroup.advantages); group "
                f"{group.group_id!r} has none, and a group-local recomputation "
                "would silently replace the batch_mean estimator"
            )
        if len(group.candidate_indices) != len(group.rollouts):
            raise ValueError("length-filtered groups require advantages attached by the controller")
        if any(r.reward is None for r in group.rollouts):
            raise ValueError("training groups without attached advantages require a reward for every rollout")
        (advantages,) = advantages_for_groups((group,), algorithm)
        if advantages is None:
            return TrainingSampleGroup(group_id=group_index, training_samples=[], metrics=[])
    samples = [
        document
        for index in group.candidate_indices
        for document in rollout_to_training_documents(
            group.rollouts[index], advantages[index], group_index=group_index, rollout_index=index,
            record_response_origins=record_response_origins,
            collect_block_ids=collect_block_ids,
        )
    ]
    from titaninfra.rl.training import WeightedTrainingSample

    if any(isinstance(s, WeightedTrainingSample) and s.loss_weight is not None for s in samples):
        if algorithm.name not in ("grpo", "ppo") or algorithm.expert_replay.enabled:
            raise ValueError("message weights require GRPO or PPO batch_mean without expert replay")
    return TrainingSampleGroup(group_id=group_index, training_samples=samples, metrics=[])


def _default_loss_config(
    algorithm: Any, *, global_vocab_size: int, collect_metrics: bool = True, rollout_slots: int | None = None
) -> Any:
    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.rl.trainer.losses.grpo import GRPOLoss

    from titaninfra.config import (
        CISPOConfig,
        DAPOConfig,
        DPPOConfig,
        DrGRPOConfig,
        GSPOConfig,
        IcePopConfig,
    )

    if isinstance(algorithm, GSPOConfig):
        from titaninfra.rl.backends.gspo import GSPOLoss

        return GSPOLoss.Config(
            collect_metrics=collect_metrics,
            clip_eps=algorithm.clip_epsilon,
            global_vocab_size=global_vocab_size,
            reduction=algorithm.loss_reduction,
        )
    if isinstance(algorithm, DrGRPOConfig):
        from titaninfra.rl.algorithms.dr_grpo import DrGRPOLoss

        if type(rollout_slots) is not int or rollout_slots <= 0:
            raise ValueError("DrGRPO requires the resolved train.global_batch_size")
        loss = DrGRPOLoss.Config(
            clip_eps=algorithm.clip_epsilon,
            global_vocab_size=global_vocab_size,
            global_token_budget=rollout_slots * algorithm.token_normalizer,
        )
    elif isinstance(algorithm, DAPOConfig):
        from torchtitan.rl.trainer.losses.dapo import DAPOLoss

        loss = DAPOLoss.Config(
            ratio_clip_low=algorithm.ratio_clip_low,
            ratio_clip_high=algorithm.ratio_clip_high,
            global_vocab_size=global_vocab_size,
        )
    elif isinstance(algorithm, CISPOConfig):
        from titaninfra.rl.backends.policy_gradient import CISPOLoss

        loss = CISPOLoss.Config(
            collect_metrics=collect_metrics,
            max_ratio=algorithm.max_ratio,
            global_vocab_size=global_vocab_size,
        )
    elif isinstance(algorithm, IcePopConfig):
        from titaninfra.rl.backends.policy_gradient import IcePopLoss

        loss = IcePopLoss.Config(
            collect_metrics=collect_metrics,
            ratio_mask_low=algorithm.ratio_mask_low,
            ratio_mask_high=algorithm.ratio_mask_high,
            global_vocab_size=global_vocab_size,
        )
    elif isinstance(algorithm, DPPOConfig):
        from titaninfra.rl.backends.policy_gradient import DPPOLoss

        loss = DPPOLoss.Config(
            collect_metrics=collect_metrics,
            divergence_threshold=algorithm.divergence_threshold,
            max_ratio=algorithm.max_ratio,
            global_vocab_size=global_vocab_size,
        )
    else:
        from titaninfra.rl.services.supervision import MessageGRPOLoss

        policy = GRPOLoss if _gae_critic(algorithm) is not None else MessageGRPOLoss
        loss = policy.Config(
            clip_eps=algorithm.clip_epsilon,
            global_vocab_size=global_vocab_size,
        )
    critic = _gae_critic(algorithm)
    if critic is not None:
        # The critic arm always runs the _skip_lm_head hidden-state protocol:
        # the ActorCriticChunkedLossWrapper owns the lm_head application (the
        # upstream ChunkedLossWrapper lifecycle) and the value head, with the
        # Task 2 actor-critic loss as the chunked inner loss.
        from titaninfra.rl.services.actor_critic.engine import (
            ActorCriticChunkedLossWrapper,
        )
        from titaninfra.rl.services.actor_critic.loss import ActorCriticLossWrapper

        return ActorCriticChunkedLossWrapper.Config(
            num_chunks=algorithm.num_loss_chunks,
            loss_fn=ActorCriticLossWrapper.Config(
                policy_loss=loss,
                value_coef=critic.value_coef,
                value_clip_eps=critic.value_clip_eps,
            ),
        )
    if algorithm.num_loss_chunks == 1 and algorithm.tis is None:
        return loss
    return ChunkedLossWrapper.Config(
        num_chunks=algorithm.num_loss_chunks,
        loss_fn=loss,
    )


def _select_engine_base(config: RLConfig, model_spec: Any) -> tuple[type[TrainingEngine], dict[str, Any]]:
    """Select the training-engine base class (and extra constructor kwargs).

    Actor-critic (gae): the ``ActorCriticTrainingEngine`` attaches the shared
    value head after the upstream model init/parallelization and before the
    optimizer/checkpointer exist. MTP architectures and PP/CP/TP parallelism
    are rejected loudly here (the engine mixin re-checks at construction) —
    value targets align exactly one value per packed main-decoder input
    position and TP would amplify the value gradients through the
    hidden-state gather.

    Expert replay (R3): when ``algorithm.expert_replay.enabled`` the
    router-substitution transform is applied to the resolved model spec HERE,
    before the engine constructor ever builds the model; the returned MoE
    global layer tuple becomes the ``ReplayState`` expectation of
    ``ExpertReplayTrainingEngine``. MTP architectures and PP/CP parallelism
    are rejected loudly here (the engine mixin re-checks at construction) —
    the recorded routes align exactly one row per packed main-decoder input
    position and only the eager non-PP path consumes them.

    Both arms together (gae x R3, Task 5): the combined
    ``ActorCriticExpertReplayTrainingEngine`` composes the two mixins over
    the same base — the training microbatch path replays the recorded routes
    exactly like the critic-free R3 arm, and the no-grad value pre-pass
    activates its own ``ReplayState`` over the identical packed routes per
    microbatch, with the value/train observations drained under separate
    keys. Disabled replay + no critic returns the legacy
    ``TrainingEngine`` base with no extra kwargs, so the disabled
    engine/Batcher/kwargs stay exactly as before.
    """
    from titaninfra.config import GSPOConfig

    spec = config.algorithm.expert_replay
    if not spec.enabled and "enabled" not in spec.model_fields_set and callable(getattr(model_spec, "traverse", None)):
        # An externally registered flavor need not advertise MoE in its name.
        # By this point the sampler has already been configured. Never switch
        # only the training engine to R3 or silently train with fresh routes.
        from torchtitan.models.common.moe import TokenChoiceTopKRouter

        if next(iter(model_spec.traverse(TokenChoiceTopKRouter.Config)), None) is not None:
            raise ValueError(
                f"MoE policy {config.model.name!r} has no verified expert_replay topology. "
                "Register its R3 layout before launching training."
            )

    if isinstance(config.algorithm, GSPOConfig):
        if getattr(model_spec, "mtp_layers", None):
            raise ValueError("GSPO requires empty model_spec.mtp_layers")
        from titaninfra.engine.train_step import TrainingEngine
        from titaninfra.rl.backends.gspo import GSPOPositionMixin

        class GSPOEngine(GSPOPositionMixin, TrainingEngine):
            pass

        return GSPOEngine, {}
    if config.algorithm.tis is not None and getattr(model_spec, "mtp_layers", None):
        raise ValueError("algorithm.tis requires empty model_spec.mtp_layers")
    critic = _gae_critic(config.algorithm)
    if critic is not None:
        if getattr(model_spec, "mtp_layers", None):
            raise ValueError(
                "actor-critic PPO does not support MTP models "
                "(model_config.mtp_layers is non-empty); value targets align "
                "exactly one value per main-decoder position."
            )
        if config.model.pp > 1:
            raise ValueError(
                "actor-critic PPO supports only the non-pipeline eager path "
                f"(pp=1): the value head reads decoder hidden states on the "
                f"last stage only; got pp={config.model.pp}."
            )
        if config.model.cp > 1:
            raise ValueError(
                "actor-critic PPO does not support context parallelism "
                "(cp=1 required): value targets align one value per packed "
                f"sequence position; got cp={config.model.cp}."
            )
        if config.model.tp > 1:
            raise ValueError(
                "actor-critic PPO requires tensor parallelism tp=1: the "
                "gathered decoder hidden states would replicate the value "
                "head on every TP rank and the hidden-gather backward would "
                "sum the redundant value gradients into a TP-fold "
                f"amplification; got tp={config.model.tp}."
            )
    expected_layers: tuple[int, ...] = ()
    if spec.enabled:
        if getattr(model_spec, "mtp_layers", None):
            raise ValueError(
                "expert replay does not support MTP models (model_config.mtp_layers is "
                "non-empty); the recorded routes align exactly one row per packed input "
                "position of the main decoder."
            )
        # PP/CP hard boundary, rejected before any engine is constructed (and
        # before the transform imports torchtitan): PP schedules never reach the
        # non-PP microbatch override, and CP shards the inputs per rank while the
        # recorded routes cover the full packed sequence, so replay rows would
        # misalign with tokens — a configuration error, not a mid-step failure.
        # The disabled legacy path is intentionally left untouched.
        if config.model.pp > 1:
            raise ValueError(
                "expert replay supports only the non-pipeline eager path (pp=1): "
                "pipeline schedules never reach _non_pp_forward_backward_microbatch, "
                "so the recorded routes would never be consumed."
            )
        if config.model.cp > 1:
            raise ValueError(
                "expert replay does not support context parallelism (cp=1 required): "
                "the recorded routes cover the full packed sequence while CP shards "
                "the inputs per rank, so replay rows would misalign with tokens."
            )
        from titaninfra.rl.expert_replay.transform import apply_expert_replay_transform

        expected_layers = apply_expert_replay_transform(model_spec, spec)
        spec.verify_binding(config.model, layer_count=len(model_spec.layers), routed_slots=expected_layers)
        logger.info(
            "RL expert replay enabled: %d MoE layers (global indices %d..%d) will replay "
            "recorded rollout routes",
            len(expected_layers),
            expected_layers[0],
            expected_layers[-1],
        )
    if config.algorithm.tis is not None:
        from titaninfra.rl.services.old_policy import OldPolicyMixin

        if spec.enabled:
            from titaninfra.rl.expert_replay.engine import ExpertReplayTrainingEngine

            class TISExpertReplayEngine(OldPolicyMixin, ExpertReplayTrainingEngine):
                pass

            return TISExpertReplayEngine, {"expert_replay_expected_layers": expected_layers}
        from titaninfra.engine.train_step import TrainingEngine

        class TISEngine(OldPolicyMixin, TrainingEngine):
            pass

        return TISEngine, {}
    if critic is not None and spec.enabled:
        from titaninfra.rl.services.actor_critic.engine import (
            ActorCriticExpertReplayTrainingEngine,
        )

        return ActorCriticExpertReplayTrainingEngine, {
            "expert_replay_expected_layers": expected_layers
        }
    if critic is not None:
        from titaninfra.rl.services.actor_critic.engine import (
            ActorCriticTrainingEngine,
        )

        return ActorCriticTrainingEngine, {}
    if spec.enabled:
        from titaninfra.rl.expert_replay.engine import ExpertReplayTrainingEngine

        return ExpertReplayTrainingEngine, {"expert_replay_expected_layers": expected_layers}
    from titaninfra.engine.train_step import TrainingEngine

    return TrainingEngine, {}


def _rl_param_groups(train_config: TrainConfig, critic: CriticConfig | None, adamw_shared: dict) -> list:
    """Optimizer param groups in FIRST-MATCH-WINS priority order.

    The upstream optimizer claims each parameter for the FIRST group whose
    pattern matches, so the optional critic value-head group is placed BEFORE
    the generic ``layer_lr_overrides``: a ``layer_lr_overrides`` pattern that
    also matches ``value_head`` (a broad ``layers``/``.*`` pattern) can never
    silently shadow the critic's dedicated ``lr_multiplier`` — the value head
    always trains at ``lr * critic.lr_multiplier`` while every other
    parameter falls through to the layer overrides unchanged. The critic
    group rides the EXISTING param-group mechanism (the same pattern/lr shape
    as ``layer_lr_overrides``); the shared LR scheduler container scales
    every group, so no new control plane exists.

    Edge case, deliberately not hidden: a ``layer_lr_overrides`` pattern that
    matches ONLY ``value_head`` parameters is redundant with the critic group
    (the critic group claims them first), so that override group matches no
    parameters of its own — the upstream optimizer then fails loudly with
    "matched no parameters" rather than silently accepting a dead override.
    Remove such a redundant override when setting ``lr_multiplier``.
    """
    from torchtitan.components.optim import AdamW

    from titaninfra.engine._pretrain_helpers import _layer_lr_adamw_groups

    param_groups: list[AdamW.Config] = []
    if critic is not None and critic.lr_multiplier is not None:
        param_groups.append(
            AdamW.Config(
                pattern=".*value_head.*",
                lr=train_config.optimizer.lr * critic.lr_multiplier,
                **adamw_shared,
            )
        )
    return param_groups + _layer_lr_adamw_groups(train_config, adamw_shared)


def _default_engine_factory(
    config: RLConfig, hf_ckpt_path: str, *, checkpoint_step: int | None = None, deterministic: bool = False
) -> TrainingEngine:
    """Construct the uninitialized ``TrainingEngine`` on the pretrain
    model-spec path (no root Trainer, no dataloader, no external RL
    framework/TorchStore)."""
    from titaninfra.rl.numerics import verify_worker_numerics

    validate_rl_kernel_overrides(config)
    numerics = verify_worker_numerics(config)
    if isinstance(config, RLConfig):
        validate_rl_mesh(config, worker_world_size=worker_world_size())
    _validate_rl_vision_training(config.model, config.train)
    from torchtitan.components.optim.optim import Optim
    from torchtitan.config.configs import CommConfig, DebugConfig, PrecisionConfig, TrainingConfig
    from torchtitan.config.validation import validate_model_training_config
    from torchtitan.training_engine import TrainingEngine as TorchTitanTrainingEngine

    from titaninfra.checkpointing import TitanInfraCheckpointManager
    from titaninfra.config.train import resolve_lr_schedule
    from titaninfra.engine._pretrain_helpers import (
        _adamw_shared_kwargs,
        _build_lora_checkpoint_type_map,
        _build_optimizer_config,
        _resolve_training_execution,
        validate_initial_checkpoint,
    )
    from titaninfra.engine.pretrain import _apply_lora_transform, _is_hf_path, _training_base_spec, build_model_spec
    from titaninfra.engine.train_step import (
        install_torch_dist_set_timeout_compat,
    )
    from titaninfra.optimizers.resume import LRSchedulersContainer
    from titaninfra.profiling import build_profiler_config
    from titaninfra.utils.optim_load_compat import (
        install_preserve_state_dtype_on_load_compat,
    )
    from titaninfra.utils.resume import resolve_checkpoint_config

    # Node torch compat (2.15 still delegates through these shims).
    install_torch_dist_set_timeout_compat()
    install_preserve_state_dtype_on_load_compat()

    model_config = config.model
    train_config = config.train
    monitoring = resolve_schedule(train_config, rl=True)
    checkpoint = monitoring.checkpoint

    family, flavor = model_config.parse_name()
    model_spec = _training_base_spec(model_config, train_config)
    validate_pipeline_stages(model_config, model_spec)
    if getattr(config, _PRE_W2_KEY, False):
        from titaninfra.models.inkling2_loop.expert_weight_placement import configure_mini_pre_w2

        model_spec = configure_mini_pre_w2(model_spec)
    from titaninfra.recipes.action.assets import bind_override

    vocab_plan = bind_override(model_spec, family, hf_ckpt_path)
    model_spec = build_model_spec(
        model_config, train_config, stage="rl", rl_mtp=getattr(config, "mtp", None), base_spec=model_spec
    )
    if model_config.attn_backend == "flex" and not (config.deterministic_training or deterministic):
        if not config.flex_attention_autotune:
            from titaninfra.rl.services.flex_attention import RLFlexCompileConfig

            model_spec.local_compile = RLFlexCompileConfig(regions=list(model_spec.local_compile.regions))
        logger.info("RL FlexAttention autotune=%s", config.flex_attention_autotune)
    if model_config.kernels.overrides:
        from titaninfra.rl.services.kernel_binding import bind_trainer_kernels

        model_spec = bind_trainer_kernels(config, model_spec)
    if model_config.lora is not None:
        if _gae_critic(config.algorithm) is not None:
            raise ValueError("LoRA cannot classify a separately attached critic value_head for checkpointing")
        model_spec = _apply_lora_transform(model_spec, model_config)
    ckpt_setup = resolve_checkpoint_config(
        resume_from=train_config.resume_from if checkpoint_step is None else None,
        save_weights=checkpoint.enabled,
        ckpt_subdir=(
            str(_checkpoint_root(config)) if train_config.resume_from and not checkpoint.enabled
            else train_config.ckpt_subdir
        ),
        dump_folder=train_config.dump_folder,
        hf_ckpt_path=hf_ckpt_path,
        task_name=None,
        stage="rl",
        initial_load_path=train_config.initial_load_path,
        initial_load_in_hf=train_config.initial_load_in_hf,
        is_hf_path_fn=_is_hf_path,
    )
    validate_initial_checkpoint(ckpt_setup)
    _check_pre_w2_initial_load(config, ckpt_setup)

    model_param_checkpoint_type_map = _build_lora_checkpoint_type_map(model_config)
    if _gae_critic(config.algorithm) is not None:
        from torchtitan.config.function import CallableFunction

        from titaninfra.rl.services.actor_critic.engine import critic_checkpoint_type

        model_param_checkpoint_type_map = CallableFunction.Config(fn=critic_checkpoint_type)

    schedule_settings = resolve_lr_schedule(train_config, main_steps=train_config.steps)
    _adamw_shared = _adamw_shared_kwargs(train_config)
    critic = _gae_critic(config.algorithm)
    param_groups = _rl_param_groups(train_config, critic, _adamw_shared)

    # Upstream split: TorchTitanTrainingEngine.Config has NO precision field (a real
    # TypeError otherwise); the constructor takes precision independently.
    precision_config = PrecisionConfig(**numerics.trainer_precision)
    execution = _resolve_training_execution(model_config, train_config, model_spec, rl=config)
    engine_config = TorchTitanTrainingEngine.Config(
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=microbatch_token_capacity(train_config),
            # The controller closes the update. Packing supplies the actual loss token counts.
            num_tokens_per_train_step=-1,
            steps=train_config.steps,
            disable_accelerator_graphs=execution.disable_accelerator_graphs,
            accelerator_graph_per_microbatch_group=execution.accelerator_graph_per_microbatch_group,
            preprocess_microbatch_groups_lazily=execution.preprocess_microbatch_groups_lazily,
        ),
        parallelism=model_config.to_torchtitan_parallelism_config(),
        loss=_default_loss_config(
            config.algorithm,
            rollout_slots=train_config.global_batch_size,
            global_vocab_size=vocab_plan["output"] if vocab_plan else model_spec.vocab_size,
            collect_metrics=monitoring.metrics.enabled,
        ),
        optim=Optim.Config(
            optimizer=_build_optimizer_config(
                train_config, param_groups, model_config, model_spec=model_spec, stage="rl", rl_mtp=config.mtp
            ),
            lr_scheduler=LRSchedulersContainer.Config(**schedule_settings),
            max_norm=train_config.max_grad_norm,
        ),
        checkpointer=TitanInfraCheckpointManager.Config(
            folder=ckpt_setup.ckpt_subdir,
            load_only=not checkpoint.enabled,
            interval=train_config.ckpt_interval,
            keep_latest_k=train_config.keep_latest_k,
            initial_load_path=ckpt_setup.initial_load_path,
            initial_load_in_hf=ckpt_setup.initial_load_in_hf,
            initial_load_model_only=(
                ckpt_setup.initial_load_in_hf
                if train_config.initial_load_model_only is None
                else train_config.initial_load_model_only
            ),
            load_step=_engine_load_step(checkpoint_step, train_config.resume_from, ckpt_setup.load_step),
            exclude_from_loading=train_config.exclude_from_loading,
            async_mode=train_config.async_checkpoint,
            last_save_model_only=train_config.last_save_model_only,
            last_save_in_hf=train_config.last_save_in_hf,
            export_dtype=train_config.export_dtype,
            enable_first_step_checkpoint=train_config.enable_first_step_checkpoint,
            # The critic and adapter paths each own a distinct checkpoint schema.
            # Ordinary actor training retains TorchTitan's default classification.
            model_param_checkpoint_type_map=model_param_checkpoint_type_map,
        ),
        # TrainingEngine initializes its distributed runtime inside __init__.
        debug=DebugConfig(
            seed=train_config.seed, deterministic=deterministic or config.deterministic_training,
            distinct_seed_mesh_axes=model_config.torchtitan_seed_axes(),
        ),
        activation_remat=model_config.to_torchtitan_activation_checkpoint_config(),
        profiler=build_profiler_config(train_config),
        comm=CommConfig(
            init_timeout_seconds=train_config.comm_init_timeout_seconds,
            train_timeout_seconds=train_config.comm_train_timeout_seconds,
        ),
    )
    validate_model_training_config(
        model_spec,
        parallelism=engine_config.parallelism,
        training=engine_config.training,
        debug=engine_config.debug,
        activation_remat=engine_config.activation_remat,
        max_num_documents=config.max_num_documents,
    )
    logger.info(
        "RL trainer engine config resolved: family=%s/%s, dump_folder=%s, ckpt=%s",
        family,
        flavor,
        ckpt_setup.dump_folder,
        ckpt_setup.ckpt_subdir,
    )
    engine_base_cls, engine_extra_kwargs = _select_engine_base(config, model_spec)
    engine_cls: type[TrainingEngine] = engine_base_cls
    freeze_patterns = tuple(config.train.freeze_params or ())
    vision_options = getattr(config.train, "vision_training", None)
    if freeze_patterns or vision_options is not None:
        # TrainingEngine builds model_parts inside initialize() and the
        # optimizer immediately after; the only correct freeze point is the
        # model-build hook, so frozen parameters are never claimed by the
        # optimizer (upstream skips requires_grad=False) and never receive a
        # gradient. The service-side pre-initialize freeze covers engines
        # whose model parts already exist. The base is
        # ExpertReplayTrainingEngine when expert replay is enabled and
        # TrainingEngine otherwise; the freeze hook composes with
        # either base unchanged.
        class _RLExplicitFreezeEngine(engine_base_cls):
            def _initialize_model(self, *, hf_assets_path, create_seed_checkpoint=False):
                super()._initialize_model(
                    hf_assets_path=hf_assets_path,
                    create_seed_checkpoint=create_seed_checkpoint,
                )
                if vision_options is not None:
                    _apply_rl_vision_freeze(self.model_parts, vision_options, freeze_patterns)
                try:
                    self.parameter_ownership = resolve_parameter_ownership(
                        self.model_parts, freeze_params=freeze_patterns, vision_roots=RL_VISION_ROOTS
                    )
                    self.parameter_ownership.apply(self.model_parts)
                except ValueError as exc:
                    raise TrainerStateError(str(exc)) from exc

        engine_cls = _RLExplicitFreezeEngine
    return engine_cls(
        engine_config,
        model_config=model_spec,
        precision=precision_config,
        max_num_documents=config.max_num_documents,
        output_dir=ckpt_setup.dump_folder,
        **engine_extra_kwargs,
    )


def _batcher_layout(model: ModelConfig, train: TrainConfig, engine: Any) -> dict[str, int]:
    """Bind the packer's rectangular grid to the initialized engine."""
    slots = microbatch_token_capacity(train)
    count = model.num_pp_microbatches
    config = getattr(engine, "config", None)
    parallelism = getattr(config, "parallelism", None)
    training = getattr(config, "training", None)
    if getattr(parallelism, "num_pp_microbatches", count) != count:
        raise TrainerStateError("engine and model.num_pp_microbatches disagree")
    if getattr(training, "num_tokens_per_microbatch_per_dp_rank", slots) != slots:
        raise TrainerStateError("engine token capacity disagrees with train.local_batch_size * train.seq_len")
    return {
        "num_tokens_per_microbatch_per_dp_rank": slots,
        "max_context_length": train.seq_len,
        "dp_degree": _dp_degree(engine),
        "num_pp_microbatches": count,
    }


def _validate_packed_grid(grid: Sequence[Any], engine: Any, layout: Mapping[str, Any]) -> None:
    """Check physical rows before selecting a DP column or trimming padding."""
    if not grid:
        raise TrainerStateError("the RL batcher returned no accumulation groups")
    if (
        getattr(engine, "_forward_backward_accelerator_graph_enabled", False)
        and not getattr(engine, "_accelerator_graph_per_microbatch_group_enabled", False)
        and len(grid) != 1
    ):
        raise TrainerStateError("RL all_groups graph replay requires one packed group. Use per_group or off.")
    count = layout["num_pp_microbatches"]
    dp = layout["dp_degree"]
    slots = layout["num_tokens_per_microbatch_per_dp_rank"]
    for group in grid:
        if len(group) != count:
            raise TrainerStateError(f"packed group has {len(group)} rows, expected model.num_pp_microbatches={count}")
        for row in group:
            if len(row) != dp:
                raise TrainerStateError(f"packed row has {len(row)} columns, expected DP degree {dp}")
            for leaf in row:
                tokens = getattr(leaf, "input", None)
                if tokens is not None and tokens.numel() != slots:
                    raise TrainerStateError(
                        f"packed microbatch requires train.local_batch_size * train.seq_len={slots} slots"
                    )


def _default_batcher_factory(**kwargs: Any) -> Any:
    """Build the upstream in-process ``Batcher`` (no actor RDMA).

    When the ``expert_replay`` spec is present (expert replay enabled) the
    same ``.build(...)`` path constructs the ``ExpertReplayBatcher`` subclass
    instead; when the ``actor_critic`` marker is present (the gae arm) it
    constructs the ``ActorCriticBatcher`` subclass packing the value fields.
    Both markers together (gae x R3, Task 5) construct the
    ``ActorCriticExpertReplayBatcher``, which packs the value fields AND the
    routing rows into one microbatch. Without either the config is the plain
    message-aware Batcher with the same construction arguments.
    """
    from titaninfra.rl.services.supervision import MessageBatcher

    kwargs = dict(kwargs)
    rdma_min_tensor_bytes = kwargs.pop("rdma_min_tensor_bytes")
    if rdma_min_tensor_bytes is not None:
        raise ValueError("the RL trainer batcher must run in-process: rdma_min_tensor_bytes=None")
    max_num_documents = kwargs.pop("max_num_documents", None)
    expert_replay = kwargs.pop("expert_replay", None)
    actor_critic = kwargs.pop("actor_critic", None)
    hf_assets_path = kwargs.pop("hf_assets_path")
    pad_id = kwargs.pop("pad_id")
    if pad_id is None:
        pad_id = _pad_id_from_assets(hf_assets_path)
    if actor_critic is not None and expert_replay is not None:
        from titaninfra.rl.services.actor_critic.batcher import (
            ActorCriticExpertReplayBatcher,
        )

        config = ActorCriticExpertReplayBatcher.Config(
            expert_replay=expert_replay,
            rdma_min_tensor_bytes=None,
            max_num_documents=max_num_documents,
        )
    elif actor_critic is not None:
        from titaninfra.rl.services.actor_critic.batcher import ActorCriticBatcher

        config = ActorCriticBatcher.Config(rdma_min_tensor_bytes=None, max_num_documents=max_num_documents)
    elif kwargs.pop("image_inputs", False):
        from titaninfra.rl.vision_batcher import InklingVisionExpertReplayBatcher, VisionBatcher

        vision_kwargs = dict(
            rdma_min_tensor_bytes=None,
            max_num_documents=max_num_documents,
            hf_assets_path=hf_assets_path,
            family=kwargs.pop("image_family", "kimi_vl"),
        )
        if expert_replay is None:
            config = VisionBatcher.Config(**vision_kwargs)
        else:
            config = InklingVisionExpertReplayBatcher.Config(expert_replay=expert_replay, **vision_kwargs)
    elif expert_replay is None:
        config = MessageBatcher.Config(rdma_min_tensor_bytes=None, max_num_documents=max_num_documents)
    else:
        from titaninfra.rl.expert_replay.batcher import ExpertReplayBatcher

        config = ExpertReplayBatcher.Config(
            expert_replay=expert_replay,
            rdma_min_tensor_bytes=None,
            max_num_documents=max_num_documents,
        )
    return config.build(
        pad_id=pad_id,
        **kwargs,
    )


def _mini_base_image_batcher(
    hf_ckpt_path: str | Path, *, supervision_format: str, assets: Mapping[str, str]
) -> Callable[..., Any]:
    """Bind the Mini Base image batcher to its already verified B export.

    The caller verifies the full export and binds it and the ordered selection
    to task_pair_digest. The tokenizer profile alone cannot identify the SFT
    generation boundary. Base has a real pad distinct from its supervised EOS.
    """
    import hashlib

    from titaninfra.config._inkling2 import MODEL_FLAVORS

    root = Path(hf_ckpt_path).resolve(strict=True)
    if supervision_format != "inkling2-base/geometry3k-shared-v3" or any(
        (root / name).exists()
        for name in ("chat_template.jinja", "chat_templates", "vocab_override.json", "hf_quant_config.json")
    ):
        raise ValueError("expected a floating Mini Base shared-v3 export without Chat or Action overrides")
    files = (
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "processor_config.json",
    )
    for name in files:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or linked Mini Base asset: {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != assets.get(name):
                raise ValueError(f"Mini Base asset differs from the B inventory: {name}")
    model, generation, tokenizer = (json.loads((root / name).read_bytes()) for name in files[:3])
    pad_id, eos_id = 199998, 199999
    if (
        model.get("model_type") != "inkling2_loop"
        or "quantization_config" in model
        or tokenizer.get("message_recipe") != "inkling2-base/geometry3k-v1"
        or tokenizer.get("chat_template")
        or (tokenizer.get("pad_token"), tokenizer.get("eos_token")) != ("<|unused|>", "<|endoftext|>")
        or any(
            (cfg.get("pad_token_id"), cfg.get("eos_token_id")) != (pad_id, eos_id)
            for cfg in (model, model.get("text_config", {}), generation)
        )
    ):
        raise ValueError("wrong Mini Base profile, PAD or EOS")

    def build(**kwargs: Any) -> Any:
        if (
            Path(kwargs["hf_assets_path"]).resolve(strict=True) != root
            or kwargs.get("pad_id") not in (None, pad_id)
            or kwargs.get("image_inputs", True) is not True
            or kwargs.get("image_family", "inkling2_loop") != "inkling2_loop"
            or kwargs.get("actor_critic") is not None
        ):
            raise ValueError("Mini Base image batcher requires the bound B path, PAD and image family")
        spec = kwargs.get("expert_replay")
        shape = MODEL_FLAVORS["Mini"]
        if (
            spec is None
            or not spec.enabled
            or (spec.num_hidden_layers, spec.num_experts, spec.top_k)
            != (shape.num_layers, shape.num_experts, shape.top_k)
            or (spec.loop_start, spec.loop_end, spec.loop_passes)
            != (shape.loop.start, shape.loop.end, shape.loop.passes)
        ):
            raise ValueError("Mini Base image batcher requires ordered Mini expert replay")
        kwargs.update(pad_id=pad_id, image_inputs=True, image_family="inkling2_loop")
        return _default_batcher_factory(**kwargs)

    return build


def _default_weight_client_factory(generator_config: Any) -> VLLMWeightSyncClientAdapter:
    """Bridge the existing async ``VLLMWeightClient`` onto the official sync
    weight-sync protocol (the NCCL engine drives it from ``send_weights``,
    which the service runs via ``asyncio.to_thread``)."""
    from titaninfra.rl.backends.vllm.weights import VLLMWeightClient

    return VLLMWeightSyncClientAdapter(VLLMWeightClient(generator_config))


def _default_transfer_factory(
    *,
    backend: str,
    rank: int,
    client: Any,
    source: Any,
    generator_config: Any,
    master_port: int | None = None,
    channel_plan: Any = None,
) -> Any:
    """Rendezvous the official vLLM trainer-side transfer engine.

    Dense channels use the agreed trainer and worker topology.
    The rendezvous host comes from that replica's URL. ``master_port`` is
    assigned by the multi-replica publisher; direct callers may override the
    default through ``TITANINFRA_RL_NCCL_PORT``. The inference worker count
    remains env-overridable for the single-replica live GPU harness.
    """
    if backend not in ("nccl", "sparse_nccl"):
        raise ValueError(f"unsupported vLLM weight backend: {backend!r}")
    from urllib.parse import urlsplit

    host = urlsplit(generator_config.base_url).hostname or "127.0.0.1"
    if master_port is None:
        master_port = int(os.environ.get("TITANINFRA_RL_NCCL_PORT", "29500"))
    num_inference_workers = int(os.environ.get("TITANINFRA_RL_NCCL_INFERENCE_WORKERS", "1"))
    if backend == "sparse_nccl":
        from vllm.distributed.weight_transfer.sparse_nccl_engine import (
            SparseNCCLTrainerInitInfo,
            SparseNCCLTrainerWeightTransferEngine,
        )

        info = SparseNCCLTrainerInitInfo(
            master_address=host,
            master_port=master_port,
            world_size=1 + num_inference_workers,
            rank=rank,
        )
        return SparseNCCLTrainerWeightTransferEngine.trainer_init(info, client=client)

    from vllm.distributed.weight_transfer import WeightTransferTrainerFactory
    from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo

    from titaninfra.rl.weights.nccl_fanout import fits_pack_buffer

    if channel_plan is None or (channel_plan.replica, channel_plan.port) != (
        generator_config.base_url, master_port
    ):
        raise ValueError("Dense transfer requires a matching replica preflight")
    init_info = NCCLTrainerInitInfo(
        master_address=host,
        master_port=master_port,
        world_size=channel_plan.world_size,
        rank=rank,
        packed=fits_pack_buffer(source.metadata, NCCLTrainerInitInfo.packed_buffer_size_bytes),
    )
    logger.info(
        "RL weight transfer rendezvous: backend=nccl rank=%d master=%s:%d world_size=%d",
        rank,
        host,
        master_port,
        channel_plan.world_size,
    )
    return WeightTransferTrainerFactory.trainer_init(
        init_info=init_info,
        client=client,
        source=source,
    )


def _trainer_device_rank(config: RLConfig, device_ids: tuple[str, ...]) -> int:
    """Check the single-host Monarch allocation before initializing the engine."""
    count = config.resources.trainer_gpus
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if len(device_ids) != count or len(set(device_ids)) != count or mask != ",".join(device_ids):
        raise ValueError(
            f"Trainer CUDA_VISIBLE_DEVICES={mask!r} must match {count} unique trainer_device_ids={device_ids!r} "
            "in allocation order."
        )
    if os.environ.get("WORLD_SIZE") != str(count):
        raise ValueError(f"Trainer WORLD_SIZE must equal resources.trainer_gpus={count}")
    rank = os.environ.get("LOCAL_RANK")
    if rank not in {str(i) for i in range(count)} or os.environ.get("RANK") != rank:
        raise ValueError(f"Single-host trainer RANK must equal LOCAL_RANK={rank!r} in [0, {count})")
    import torch

    visible = torch.cuda.device_count()
    if visible != count:
        raise ValueError(f"Trainer CUDA reports {visible} devices but resources.trainer_gpus={count}")
    return int(rank)


def _verify_trainer_placement(
    config: RLConfig, context: Any, device_ids: tuple[str, ...], rank: int
) -> dict[str, Any]:
    """Check the actual TorchTitan meshes, including singleton expert shards."""
    import torch

    expected = validate_rl_mesh(config, worker_world_size=context.world_size)
    actual_device = torch.cuda.current_device()
    if actual_device != rank:
        raise ValueError(f"Trainer CUDA current_device={actual_device} must match LOCAL_RANK={rank}")
    from titaninfra.planning.mesh import Mesh
    from titaninfra.planning.verification import verify_engine_mesh

    groups = verify_engine_mesh(Mesh(**expected), context, rank=rank)
    return dict(rank=rank, device_id=device_ids[rank], trainer_device_ids=list(device_ids), groups=groups, **expected)


def _stream_behavior_version(group: RolloutGroup, expected_version: int, max_age: int) -> int:
    siblings = {rollout.policy_version for rollout in group.rollouts}
    if len(siblings) != 1:
        raise TrainerStateError(f"stream group {group.group_id!r} has mixed behavior versions")
    (version,) = siblings
    _check_stream_behavior_version(group.group_id, version, expected_version, max_age)
    return version


def _check_stream_behavior_version(group_id: str, version: int, expected_version: int, max_age: int) -> None:
    if type(version) is not int or not 0 <= version <= expected_version:
        raise TrainerStateError(f"stream group {group_id!r} has invalid behavior version")
    if expected_version - version > max_age:
        raise TrainerStateError(f"stream group {group_id!r} exceeds maximum policy age")


class RLTrainerService:
    """Owns the RL trainer engine lifecycle for the synchronous controller.

    Args:
        config: the frozen :class:`RLConfig` recipe (shared ModelConfig /
            TrainConfig identity, token_mean GRPO, nccl weight backend).
        hf_ckpt_path: resolved path to the pinned HF snapshot; doubles as the
            export-scope revision evidence and the hf assets path.
        engine_factory: ``(config, hf_ckpt_path) -> uninitialized engine``;
            the default builds ``TrainingEngine`` on the pretrain
            spec path and lazily imports torchtitan.
        batcher_factory: ``(**kwargs) -> upstream Batcher``; the default
            builds it in-process (``rdma_min_tensor_bytes=None``).
        weight_client_factory: ``(generator_config) -> official-sync-protocol
            client``; the default bridges the async ``VLLMWeightClient``.
        transfer_factory: ``(*, backend, rank, client, source,
            generator_config) -> official transfer engine``; the default
            calls ``WeightTransferTrainerFactory.trainer_init``.
        group_bridge: ``(rollout_group, algorithm) -> upstream
            TrainingSampleGroup``; the default is the real Task 2 bridge with a
            service-allocated stable ``group_index`` per ``group_id``.
    """

    def __init__(
        self,
        config: RLConfig,
        hf_ckpt_path: str,
        *,
        engine_factory: Callable[[RLConfig, str], TrainingEngine] | None = None,
        batcher_factory: Any = None,
        weight_client_factory: Any = None,
        transfer_factory: Any = None,
        group_bridge: Any = None,
        generator_configs: Sequence[Any] | None = None,
        trainer_device_ids: tuple[str, ...] | None = None,
        planned_shapes: ShapeReport | None = None,
        task_pair_digest: str | None = None,
        checkpoint_step: int | None = None,
        draft_binding: Any = None,
        draft_optimizer: DraftOptimizerBinding | None = None,
        require_native_route_audit: bool = False,
    ) -> None:
        if not isinstance(hf_ckpt_path, str) or not hf_ckpt_path:
            raise ValueError(f"hf_ckpt_path must be a non-empty string, got {hf_ckpt_path!r}")
        self._config = config
        self._plan = resolve_schedule(config.train, rl=True)
        # An explicit replay audit must work on a sealed, logging-off recipe.
        # This request belongs to the caller, never to checkpoint identity.
        if type(require_native_route_audit) is not bool:
            raise TypeError("require_native_route_audit must be a bool")
        self._compare_native_routes = self._plan.enabled or require_native_route_audit
        from titaninfra.recipes.action.assets import read_override

        self._hf_ckpt_path = hf_ckpt_path
        self._vocab_override = read_override(hf_ckpt_path)
        if config.mtp is not None and config.mtp.detached and self._vocab_override is not None:
            raise ValueError("mtp requires the original Inkling-2-Mini vocabulary without overrides")
        self._engine_factory = engine_factory
        self._batcher_factory = batcher_factory or _default_batcher_factory
        self._mini_base_images = config.generator.image_inputs and config.renderer.family == "inkling2_loop"
        if self._mini_base_images:
            from titaninfra.rl.weights.inkling_base import verified_assets

            if not task_pair_digest or batcher_factory is not None:
                raise TrainerStateError("Mini Base needs a bound task pair and the native image replay batcher")
            self._batcher_factory = _mini_base_image_batcher(
                hf_ckpt_path,
                supervision_format="inkling2-base/geometry3k-shared-v3",
                assets=verified_assets(hf_ckpt_path),
            )
            self._compare_native_routes = True
        self._weight_client_factory = weight_client_factory or _default_weight_client_factory
        self._transfer_factory = transfer_factory or _default_transfer_factory
        self._group_bridge = group_bridge if group_bridge is not None else self._default_group_bridge
        self._task_pair_digest = task_pair_digest
        self._draft_binding = draft_binding
        self._draft_optimizer = draft_optimizer
        if (config.generator.inkling2_dspark == "online") != (draft_binding is not None):
            raise ValueError("online draft publication requires the controller's attempt binding")
        self._checkpoint_step = checkpoint_step
        self._trainer_device_ids = trainer_device_ids
        self._planned_shapes = planned_shapes
        if generator_configs is None:
            if config.renderer.family == "qwen3":
                from titaninfra.rl.numerics import resolve_generator_replica

                generator_configs = (resolve_generator_replica(config, 0),)
            else:
                generator_configs = (config.generator_for_replica(),)
        self._generator_configs = tuple(generator_configs)
        if not self._generator_configs:
            raise ValueError("RLTrainerService requires at least one generator config")

        self._engine: TrainingEngine | None = None
        self._mtp: Any = None
        self._muon_expert_probe: Any = None
        self._batcher: Any = None
        self._batcher_kwargs: dict[str, Any] | None = None
        self._transfer_engines: list[Any] = []
        self._publish_incomplete = False
        self._transfer_clients: list[Any] = []
        self._transfer_source: Any = None
        self._text_export: tuple[HFExportScope, tuple[str, ...]] | None = None
        self._transfer_rank: int | None = None
        self._resume_state = _MirroredState()
        self._plain_sync_durable_state = None
        self._restored_consecutive_empty: int | None = None
        self._joint_state: dict[str, Any] | None = None
        self._group_indices: dict[str, int] = {}
        self._next_group_index = 0
        self._version = 0
        self._initialized = False
        self._closed = False
        # DCP runs in a worker thread that cannot be stopped by asyncio
        # cancellation. Serialize save and close so teardown cannot race it.
        self._checkpoint_lifecycle_lock = asyncio.Lock()
        self._logprob_observer: Any = None
        self._stream_update: StreamTrainingUpdate | None = None
        self._stream_failed = False

    # -- lifecycle -----------------------------------------------------------

    async def initialize(self) -> None:
        """Construct the engine, load weights/checkpoint, wire hooks + batcher."""
        if self._closed:
            raise TrainerStateError("trainer service is closed")
        if self._initialized:
            raise TrainerStateError("trainer service is already initialized")
        # Validate before mesh setup, checkpoint reads or invoking a custom engine factory.
        from titaninfra.rl.numerics import verify_worker_numerics

        validate_rl_kernel_overrides(self._config)
        numerics = verify_worker_numerics(self._config, self._generator_configs)
        if self._config.renderer.family == "qwen3":
            from titaninfra.rl.numerics import resolve_generator_replica, verify_replica_fields

            if len(self._generator_configs) != 1:
                raise ValueError("Qwen3 requires a single generator for publication")
            target = resolve_generator_replica(self._config, 0)
            verify_replica_fields(target, self._generator_configs[0])
            self._generator_configs = (target,)
        validate_pipeline_batch(self._config.model, self._config.train, stage="rl")
        validate_rl_mesh(self._config, worker_world_size=worker_world_size())
        device_ids = self._trainer_device_ids
        device_rank = _trainer_device_rank(self._config, device_ids) if device_ids is not None else None
        _validate_rl_vision_training(self._config.model, self._config.train)
        if _checkpoint_renderer_effort(self._config) is not None and self._checkpoint_step:
            _check_renderer_effort_on_disk(
                self._config, _checkpoint_root(self._config) / f"step-{self._checkpoint_step}" / _SIDECAR_NAME
            )
        if self._checkpoint_step:
            checkpoint_sidecar = _checkpoint_root(self._config) / f"step-{self._checkpoint_step}" / _SIDECAR_NAME
            _check_flex_dynamic_on_disk(self._config, checkpoint_sidecar)
            _check_opt_in_on_disk(self._config, checkpoint_sidecar, _PRE_W2_KEY, bind_optimizer=True)
            _check_hf_export_dtypes_on_disk(checkpoint_sidecar, _match_hf_export_dtypes(self._config))
        if getattr(self._config, _PRE_W2_KEY, False) and self._engine_factory is not None:
            raise TrainerStateError(f"{_PRE_W2_KEY} requires the standard Mini trainer factory")
        deepep_worker = None
        if getattr(self._config.model, "ep_backend", None) in ("deepep", "hybridep"):
            from titaninfra.engine._deepep import check_ep_worker

            deepep_worker = check_ep_worker(self._config.model.ep_backend)
        if self._engine_factory is None:
            engine = _default_engine_factory(self._config, self._hf_ckpt_path, checkpoint_step=self._checkpoint_step)
        else:
            engine = self._engine_factory(self._config, self._hf_ckpt_path)
        self._engine = engine
        if self._config.algorithm.expert_replay.enabled:
            from titaninfra.rl.expert_replay.engine import ExpertReplayEngineMixin

            if isinstance(engine, ExpertReplayEngineMixin):
                engine.compare_native_routes = self._compare_native_routes
        # RL explicit freeze on the shared TrainConfig.freeze_params recipe.
        # When model parts already exist (colocated/test engines), freeze them
        # BEFORE engine.initialize; the real factory instead freezes inside
        # the engine at the model-build hook — after the model exists and
        # before the optimizer claims parameters, so frozen params never get
        # an optimizer slot or a gradient.
        freeze_patterns = tuple(self._config.train.freeze_params or ())
        vision_options = getattr(self._config.train, "vision_training", None)
        if vision_options is not None and self._engine_factory is not None:
            parts = getattr(engine, "model_parts", ())
            if not parts:
                raise TrainerStateError(
                    "custom RL vision freezing requires model_parts before optimizer initialization"
                )
            _apply_rl_vision_freeze(parts, vision_options, freeze_patterns)
        if freeze_patterns and hasattr(engine, "model_parts"):
            _apply_explicit_freeze(engine.model_parts, freeze_patterns)
        extra_states: dict[str, Any] = {"resume": self._resume_state}
        mtp = getattr(self._config, "mtp", None)
        if mtp is not None and mtp.detached:
            from titaninfra.rl.services.inkling2_mtp import OnlineDraft
            from titaninfra.speculative.binding import bind_draft_optimizer

            private = self._draft_optimizer or bind_draft_optimizer(mtp, self._config.train.optimizer)
            self._mtp = OnlineDraft(
                self._config.mtp,
                optimizer=private.optimizer,
                audit_gradients=self._config.deterministic_training,
                probe_forward=self._plan.rl.inkling2_forward_probe,
                probe_loss=self._plan.rl.inkling2_mtp_loss_probe,
                probe_router=self._plan.rl.inkling2_router_probe,
                probe_mix=self._plan.rl.inkling2_mix_probe,
            )
            if self._mtp.identity != private.recipe_sha256:
                raise ValueError("Draft optimizer differs from the controller's preflight")
            extra_states["inkling2_mtp"] = self._mtp
        if _gae_critic(self._config.algorithm) is not None:
            # RNG continuity across resume for the actor-critic arm, through
            # the existing extra-state channel; critic-free arms keep the
            # legacy checkpoint schema untouched.
            extra_states["gae_rng"] = _build_gae_rng_state()
        engine.initialize(
            hf_assets_path=self._hf_ckpt_path,
            extra_states=extra_states,
        )
        actual_world = getattr(getattr(engine, "parallelism_context", None), "world_size", None)
        if actual_world is not None:
            validate_rl_mesh(self._config, worker_world_size=actual_world)
        if getattr(self._config, _PRE_W2_KEY, False):
            from titaninfra.models.inkling2_loop.expert_weight_placement import assert_configured_mini_pre_w2

            (model,) = engine.model_parts
            assert_configured_mini_pre_w2(model)
            if getattr(engine, "_moe_aux_plugin", None) is not None:
                raise TrainerStateError(f"{_PRE_W2_KEY} does not support an additive MoE auxiliary objective")
        ownership = getattr(engine, "parameter_ownership", None)
        if ownership is not None:
            ownership.bind_optimizer(engine.model_parts, engine.optim)
        if vision_options is not None:
            _assert_rl_vision_freeze(engine, vision_options, freeze_patterns, exclude_from_clip=ownership is None)
        if self._config.deterministic_training:
            from titaninfra.models.inkling2_loop.attention import bind_deterministic_flex

            if getattr(self._config, _FLEX_DYNAMIC_KEY, False):
                options = bind_deterministic_flex(dynamic=True)
                logger.info("Mini deterministic projected FlexAttention uses dynamic compilation")
            else:
                options = bind_deterministic_flex()
            logger.info("Mini deterministic training seed=%s FlexAttention=%s", self._config.train.seed, options)
        if self._engine_factory is None:
            from titaninfra.checkpointing.execution import bind_execution

            bind_execution(engine, self._config.model)
        output = getattr(self, 'monitoring_output', None)
        if self._config.model.lora is not None:
            from titaninfra.lora import audit_lora_engine

            adapter_receipt = audit_lora_engine(
                engine, self._config.model.lora, freeze_params=self._config.train.freeze_params
            )
            if output is not None:
                output.state["lora"] = adapter_receipt
        if device_ids is not None and device_rank is not None:
            placement = _verify_trainer_placement(self._config, engine.parallelism_context, device_ids, device_rank)
            logger.info("RL trainer placement %s", json.dumps(placement, sort_keys=True))
            if output is not None:
                output.state["trainer_placement"] = placement
        kernel_receipt = None
        if self._config.model.kernels.overrides:
            from titaninfra.rl.services.kernel_binding import verify_trainer_kernels

            kernel_rank = _trainer_rank()
            kernel_receipt = verify_trainer_kernels(self._config, engine, rank=kernel_rank)
        if deepep_worker is not None:
            from titaninfra.engine._deepep import verify_deepep_engine

            # Always verify, even when this service has no monitoring output.
            execution = verify_deepep_engine(self._config.model, self._config.train, engine, deepep_worker)
            if output is not None:
                output.state["deepep_execution"] = execution
        if output is not None:
            from titaninfra.monitoring.evidence import bind_engine_evidence

            if self._engine_factory is None:
                from titaninfra.monitoring.experiment import (
                    performance_hparams,
                    record_model_execution,
                    validate_trainer_performance,
                )

                # Precision is a constructor argument separate from TorchTitanTrainingEngine.Config.
                bound = SimpleNamespace(
                    training=engine.config.training,
                    parallelism=engine.config.parallelism,
                    precision=engine.precision,
                )
                receipt = performance_hparams(
                    self._config.model, self._config.train, rl=self._config, trainer_config=bound
                )
                record_model_execution(receipt, self._config.model, getattr(engine, "model_config", None))
                output.state["trainer_performance"] = validate_trainer_performance(self._config, receipt)
            bind_engine_evidence(output, engine)
            if isinstance(self._config.train.optimizer, DistMuonConfig):
                from titaninfra.config._dist_muon import resolve_dist_muon

                if resolve_dist_muon(self._config.train, self._config.model).layout == "kimi_vl":
                    from titaninfra.rl.services.kimi_execution import optimizer_receipt

                    output.state["kimi_optimizer"] = optimizer_receipt(engine.optim.optimizers)
        if self._checkpoint_step is not None and (self._checkpoint_step or self._config.train.resume_from):
            engine.config.checkpointer.load_step = self._checkpoint_step
        if self._mtp is not None:
            self._mtp.initialize(_get_local_device())
        loaded = engine.load_checkpoint()
        if kernel_receipt is not None:
            verified = verify_trainer_kernels(self._config, engine, rank=kernel_rank, before_restore=kernel_receipt)
            if output is not None:
                output.state["kernel_overrides"] = verified
                output.persist()
        if self._planned_shapes is not None:
            from titaninfra.planning.layouts import verify_parameter_layouts
            from titaninfra.planning.mesh import Mesh

            if device_ids is None or device_rank is None:
                raise ValueError("RL parameter layout checks require a verified trainer rank and device assignment")
            mesh = Mesh(**validate_rl_mesh(self._config, worker_world_size=engine.parallelism_context.world_size))
            layout = verify_parameter_layouts(self._planned_shapes, mesh, engine.model_parts, rank=device_rank)
            if output is not None:
                output.state["observed_layouts"] = layout
                # The controller admits workers from disk before the first publication.
                output.persist()
        if self._checkpoint_step is not None and self._checkpoint_step != engine.num_completed_steps:
            raise TrainerStateError("engine restored a different step from the selected RL checkpoint")
        if self._mini_base_images:
            from titaninfra.rl.weights.inkling_base import verify_trainer_origin

            verify_trainer_origin(engine, self._hf_ckpt_path, loaded=loaded)
        if self._mtp is not None and self._config.mtp.warm_start_path is not None:
            self._mtp.maybe_warm_start(
                engine, loaded=loaded, hf_path=self._hf_ckpt_path, checkpoint_step=self._checkpoint_step,
                restored_state=self._resume_state.loaded, resume_from=self._config.train.resume_from,
                monitoring_output=output, base_image=self._config.generator.image_inputs,
            )
            if self._draft_binding is not None and engine.num_completed_steps == 0:
                warm = self._mtp.sft_warm_start_receipt
                if (
                    not warm
                    or warm["manifest_sha256"] != self._draft_binding.warm_manifest_sha256
                    or warm["source"]["target_snapshot_sha256"] != self._draft_binding.model_sha256
                ):
                    raise TrainerStateError("warm draft startup does not match the bound SFT artifact and target")
                if _trainer_rank() == 0:
                    await asyncio.to_thread(self._draft_binding.export, self._mtp, 0)
        if (
            self._config.model.name == "inkling2_loop/Mini"
            and self._vocab_override
            and self._vocab_override["action"]
            and self._engine_factory is None
            and os.environ.get("TITANINFRA_INKLING2_ACTION_TRAINER_READBACK") == "1"
            and self._checkpoint_step is None
            and self._config.train.resume_from is None
            and engine.num_completed_steps == 0
            and self._resume_state.loaded is None
        ):
            from titaninfra.rl.weights.inkling_readback import write_fresh_readback

            write_fresh_readback(engine, output, self._hf_ckpt_path, self._vocab_override, loaded=loaded)
        if ownership is not None:
            ownership.verify(engine.model_parts, engine.optim.optimizers, clipping=engine.optim.parameters)
        elif freeze_patterns:
            _assert_freeze_params_applied(engine, freeze_patterns)
        if numerics.weight_export == "qwen3_chat":
            from titaninfra.rl.backends.qwen3_weights import qwen3_export_scope

            if loaded is not True:
                raise TrainerStateError("Qwen3 requires a loaded checkpoint")
            if self._config.model.kernels.overrides and kernel_receipt is None:
                raise TrainerStateError("Missing Qwen3 trainer kernel receipt")
            weights = self._config.weights
            if self._config.generator.image_inputs or (weights.backend, weights.transfer_dtype) != ("nccl", "bfloat16"):
                raise TrainerStateError("Qwen3 text publication requires BF16 dense NCCL")
            # A tied, text-only model needs a complete parameter and HF inventory
            # before training. Keep only names and scope so publication reads live weights.
            self._text_export = qwen3_export_scope(self._config.model, engine.model_parts, self._hf_ckpt_path)
        elif getattr(self._config.model, "family", None) in ("deepseek_v3", "deepseek_v4", "qwen3_5"):
            if loaded is not True:
                raise TrainerStateError("Text GRPO requires a loaded policy checkpoint")
            if self._config.model.family == "qwen3_5" or any(
                name.startswith(_TRAIN_SIDE_VISION_PREFIXES)
                for part in engine.model_parts for name, _ in part.named_parameters()
            ):
                _assert_frozen_vision_parameters(engine)
        else:
            _assert_frozen_vision_parameters(engine)
        if vision_options is not None:
            _assert_rl_vision_freeze(engine, vision_options, freeze_patterns)
        self._logprob_observer = self._maybe_wrap_logprob_ulp(engine)
        if mtp is not None and not mtp.detached:
            from titaninfra.config.mtp import validate_prediction_updates
            from titaninfra.rl.algorithms.mtp import bind_grpo_mtp

            validate_prediction_updates(self._config.train, engine.model_parts[0], rl=True)
            bind_grpo_mtp(engine, mtp_scale=mtp.mtp_scale, collect_metrics=self._plan.metrics.enabled)
        # QK-Clip parity with pretrain's setup_training_hooks (needs the
        # optimizer and model_parts, so it lands after engine.initialize).
        optimizer = self._config.train.optimizer
        if isinstance(optimizer, MuonAdamWConfig) and optimizer.muon_qk_clip_tau is not None:
            _qk_clip_hook()(
                engine.optim.optimizers,
                engine.model_parts,
                tau=optimizer.muon_qk_clip_tau,
                head_dim=128,
                parallelism_context=getattr(engine, "parallelism_context", None),
                report_to_plugin=False,
                collect_metrics=self._plan.metrics.enabled,
            )
        self._batcher_kwargs = {
            **_batcher_layout(self._config.model, self._config.train, engine),
            "num_prompts_per_train_step": self._config.algorithm.num_prompts_per_step,
            "pad_id": None,
            "temperature": self._config.rollout.temperature,
            "rdma_min_tensor_bytes": None,
            "hf_assets_path": self._hf_ckpt_path,
        }
        if self._config.max_num_documents is not None:
            self._batcher_kwargs["max_num_documents"] = self._config.max_num_documents
        if self._config.generator.image_inputs:
            self._batcher_kwargs['image_inputs'] = True
            self._batcher_kwargs['image_family'] = self._config.renderer.family
        if self._config.algorithm.expert_replay.enabled:
            # Routes the default factory to ExpertReplayBatcher; a partial
            # batch rebuilds from these same kwargs, so the subclass
            # selection carries over automatically.
            self._batcher_kwargs["expert_replay"] = self._config.algorithm.expert_replay
        if _gae_critic(self._config.algorithm) is not None:
            # Routes the default factory to ActorCriticBatcher (packed value
            # fields + sample spans); partial batches inherit the marker from
            # these same kwargs, exactly like the expert-replay spec.
            self._batcher_kwargs["actor_critic"] = True
        self._batcher = self._batcher_factory(**self._batcher_kwargs)
        if self._plan.rl.inkling2_muon_expert_probe:
            from titaninfra.rl.diagnostics.inkling2_muon import MuonExpertProbe

            self._muon_expert_probe = MuonExpertProbe(engine)
        self._version = engine.num_completed_steps
        self._joint_state = self._restore_joint_state(engine)
        self._resume_state.value = dict(self._joint_state)
        self._initialized = True
        logger.info(
            "RL trainer service initialized at policy version %d (hf_ckpt=%s)",
            self._version,
            self._hf_ckpt_path,
        )

    def _maybe_wrap_logprob_ulp(self, engine: Any) -> Any:
        """Wrap ``engine.loss_fn`` in a LogprobULPObserver when the diagnostics
        are enabled; return the observer (``None`` when disabled).

        The wrapper replaces the instance attribute after ``engine.initialize``
        because the eager non-PP ``_forward_backward_body`` reads
        ``self.loss_fn`` dynamically per microbatch. Under pipeline
        parallelism the schedule binds the loss at initialize and would replay
        a stale observation, so P2 enables the diagnostics on non-PP engines
        only — a pp>1 engine fails loudly instead of silently degrading.
        """
        parity = self._plan.rl.parity
        if not self._plan.rl.logprob_ulp and parity.mode == "off":
            return None
        from titaninfra.rl.diagnostics.loss_observer import LogprobULPObserver

        pp = int(getattr(engine.parallelism_context, "pp", 1) or 1)
        if pp != 1:
            raise TrainerStateError(
                "logprob_ulp diagnostics require the non-PP eager path (P2): "
                f"the engine runs pp={pp}, where the pipeline schedule binds the "
                "loss at initialize and a swapped loss_fn would never be read"
            )
        loss_owner = (
            engine.loss_fn
            if self._is_chunked_engine_loss(engine)
            else engine
        )
        inner = getattr(loss_owner, "loss_fn", None)
        if inner is None:
            raise TrainerStateError(
                "logprob_ulp diagnostics could not resolve the inner loss_fn "
                "for the GRPO loss "
                f"for num_loss_chunks={self._config.algorithm.num_loss_chunks}; "
                f"engine loss is {type(getattr(engine, 'loss_fn', None)).__name__}"
            )
        observer = LogprobULPObserver(inner, parity=parity)
        loss_owner.loss_fn = observer
        logger.info(
            "RL trainer logprob ULP observer installed over %s (chunks=%d)",
            type(inner).__name__,
            self._config.algorithm.num_loss_chunks,
        )
        return observer

    def _is_chunked_engine_loss(self, engine: Any) -> bool:
        """Whether the engine's loss is the chunked wrapper (any chunk count).

        True when the config selects more than one loss chunk (the legacy
        rule) or when ``engine.loss_fn`` actually IS a ``ChunkedLossWrapper``
        — the actor-critic arm always runs the chunked wrapper, even with
        ``num_loss_chunks == 1``, so the observer-owner resolution keys off
        the actual loss type too: for a chunked loss the observer must wrap
        the INNER loss (the one that sees logits), for a plain loss it
        replaces ``engine.loss_fn``.
        """
        if self._config.algorithm.num_loss_chunks > 1:
            return True
        from torchtitan.components.loss import ChunkedLossWrapper

        return isinstance(getattr(engine, "loss_fn", None), ChunkedLossWrapper)

    async def close(self) -> None:
        """Close service-local resources idempotently; ``TrainerActor`` tears down the PG."""
        async with self._checkpoint_lifecycle_lock:
            await self._close_locked()

    async def _close_locked(self) -> None:
        """Close resources while no checkpoint save is using the engine."""
        if self._closed:
            return
        if self._stream_update is not None and not self._stream_failed:
            await self.abort_stream(self._version)
        self._closed = True
        start = time.monotonic() if self._plan.enabled else None
        transfer_done = engine_done = None
        stage = "transfer"
        try:
            transfer_engines, self._transfer_engines = self._transfer_engines, []
            self._transfer_clients = []
            for transfer_engine in transfer_engines:
                shutdown = getattr(transfer_engine, "shutdown", None)
                if callable(shutdown):
                    shutdown()
            transfer_done = time.monotonic() if start is not None else None
            stage = "engine"
            if self._engine is not None:
                self._engine.close()
            engine_done = time.monotonic() if start is not None else None
            # The engine has flushed its checkpoint writer. Drop service references
            # while TrainerActor still owns its process group. Do not force a global
            # collection, allocator synchronization or a process-group operation here.
            stage = "release"
            self._transfer_source = self._logprob_observer = None
            self._batcher = self._batcher_kwargs = None
            self._mtp = self._engine = None
            stage = "returned"
        finally:
            if start is not None:
                end = time.monotonic()
                logger.info(
                    "RL trainer service close timing pid=%d stage=%s transfer_s=%.6f engine_s=%s release_s=%s",
                    os.getpid(), stage, (transfer_done or end) - start,
                    None if transfer_done is None else (engine_done or end) - transfer_done,
                    None if engine_done is None else end - engine_done,
                )

    # -- training ------------------------------------------------------------

    async def train(self, groups: Any, expected_version: int) -> int:
        """Run exactly one optimizer step over the admitted rollout groups.

        Compatibility wrapper over :meth:`train_with_metrics`: identical
        single-step semantics, returning just the new committed policy
        version (``engine.num_completed_steps``). train() never checkpoints:
        the committed-barrier save is the owner's separate ``save_checkpoint``
        call after the controller transaction (weights published, verified,
        probed) completes.
        """
        result = await self.train_with_metrics(groups, expected_version)
        return result.policy_version

    @observed("trainer.train")
    async def train_with_metrics(self, groups: Any, expected_version: int) -> TrainStepResult:
        """Run exactly one optimizer step and return its real metric manifest.

        One packed batch contains every admitted non-degenerate group through
        either the full-step Batcher or an equivalent partial-batch Batcher,
        followed by one ``engine.forward_backward`` and one
        ``engine.optim_step`` -- never a repeated forward or optimizer pass.
        The packed grid is ``[group][microbatch][dp_rank]``; like the upstream
        controller, each engine rank consumes only its own dp column (local
        rank from the engine's dp mesh) and only those leaves are
        image-preprocessed. The version advances only when forward/backward
        and the optimizer step commit; any failure propagates unchanged and
        the oldest batch is released in a ``finally``.

        Manifest sources, all read off the real step (no fabricated keys):

        * step loss and per-microbatch loss metrics from the upstream
          ``ForwardBackwardResult`` (``loss`` / ``loss_metrics``); every
          original key is preserved verbatim and combined with the upstream
          ``combine_microbatch_metrics`` rules — ``/max`` keys max,
          ``/mean``/``_mean``/``/frac``/``_frac`` keys sum their
          pre-normalized shares, and any other key keeps its ordered
          per-microbatch values plus a ``per_microbatch_keys`` listing;
        * the grad norm returned by ``engine.optim_step()``;
        * the LRs this step actually used, read from
          ``engine.optim.lr_schedulers.get_metrics()`` BEFORE the scheduler
          advances inside the optimizer step (upstream torchtitan contract);
        * safely-readable batch statistics: the packed group count, the
          global loss/routing token counters (summed), and the batch's own
          ``metrics`` records (a Mean partial reports ``value``/``count``,
          every other value object its ``value``);
        * when expert replay is enabled, the engine's bounded drain (total
          route rows, packed padding rows, consumed layer forwards and one
          SHA-256 digest over the canonical packed route bytes — the raw
          arrays never leave the engine) plus the real upstream
          ``train_batch/num_training_samples`` sample count; disabled replay
          adds no ``expert_replay/*`` keys at all.

        Extraction ordering is a transaction invariant: everything that can
        fail (loss-metric conversion, LR read, batch statistics) is extracted
        BEFORE the optimizer commits, so a metric-extraction failure leaves
        the version un-advanced and the state knowable. The only
        post-commit extraction is the grad-norm conversion; a non-finite grad
        norm becomes ``None`` (listed under ``nonfinite_keys``), and a hard
        conversion failure raises :class:`TrainerStateError` naming the
        committed version — the commit is recorded, never ambiguous.
        """
        self._ensure_initialized()
        self._require_no_open_stream()
        if expected_version != self._version:
            raise StaleVersionError(
                f"train expected_version={expected_version} but the committed policy "
                f"version is {self._version}; refusing to train on a stale base"
            )
        groups = list(groups)
        num_prompts = self._config.algorithm.num_prompts_per_step
        if not groups:
            raise ValueError("train requires at least one non-degenerate rollout group")
        if len(groups) > num_prompts:
            raise ValueError(
                f"train accepts at most num_prompts_per_step={num_prompts} groups, "
                f"got {len(groups)}; a surplus would be silently dropped"
            )
        engine = _require_engine(self._engine)
        batcher = self._batcher_for_group_count(len(groups))
        columns = None
        record_lance = getattr(self._plan.rl, "rollout_lance", False) and hasattr(batcher, "record_lance")
        if record_lance:
            batcher.record_lance = True
        batch = None
        metrics: dict[str, Any] = {}
        nonfinite: list[str] = []
        try:
            batch, loss_by_version = self._pack_training_groups(batcher, groups)
            dp_rank, column_groups = self._packed_rank_column(batch, expected_version, metrics)
            threshold = self._config.resources.trainer_cache_release_free_fraction
            if expected_version > 0 and threshold is not None:
                metrics.update(_check_trainer_cache(threshold))
            microbatch_groups = [
                [microbatch.preprocess_images() for microbatch in group]
                for group in column_groups
            ]
            if record_lance and self._config.algorithm.name == "grpo" and self._config.algorithm.tis is None:
                try:
                    from titaninfra.rl.diagnostics.lance_records import capture_column

                    indices = {g.group_id: self._group_indices[g.group_id] for g in groups}
                    columns = (capture_column(
                        dp_rank, self._batcher_kwargs["dp_degree"], indices, microbatch_groups,
                        batch.global_loss_token_counts,
                    ),)
                except Exception as exc:
                    # Delivery will reject the missing column independently of training.
                    logger.warning("Lance column unavailable (%s)", type(exc).__name__)
            # Actor-critic (gae) arm: the no-grad value pre-pass runs over the
            # EXACT microbatch objects the training forward consumes, then the
            # per-sample GAE write-back overwrites the packed
            # advantages/returns/old_values in place. Everything here happens
            # before forward_backward, so a failure (non-finite values, span
            # corruption, empty streams, BEHAVIOR-free samples, a missing
            # engine seam) propagates with the version un-advanced and the
            # batch released in the finally below. Critic-free arms skip the
            # whole block and keep the legacy call sequence.
            critic_metrics: dict[str, Any] = {}
            gae_evidence: list[dict[str, Any]] | None = None
            if _gae_critic(self._config.algorithm) is not None:
                critic_metrics, gae_evidence = self._run_gae_value_writeback(
                    microbatch_groups,
                    batch,
                    record_evidence=self._plan.rl.record_gae_evidence,
                )
            if self._logprob_observer is not None:
                self._logprob_observer.reset(microbatch_groups=microbatch_groups)
            if self._config.algorithm.tis is not None:
                from titaninfra.rl.services.old_policy import run_tis_correction_writeback

                batch, correction = run_tis_correction_writeback(
                    engine,
                    microbatch_groups,
                    batch,
                    self._config.algorithm.tis,
                    collect_metrics=self._plan.metrics.enabled,
                )
                metrics.update(correction)
                nonfinite.extend(key for key, value in correction.items() if value is None)
            if self._plan.rl.block_metrics:
                from titaninfra.rl.diagnostics.blocks import policy_counts

                # Action runs need a zero count on ranks with no surviving
                # action positions for complete DP coverage at projection.
                action_enabled = bool(self._vocab_override and self._vocab_override["action"])
                metrics.update(policy_counts(microbatch_groups, include_action=action_enabled))
                metrics["block_dp_rank"] = dp_rank
            counts = batch.global_loss_token_counts
            if hasattr(counts, "numel") and counts.item() == 0:
                raise TrainerStateError("zero supervised tokens: refusing optimizer step; check rollout.message_mask")
            compute_start = time.monotonic()
            capture = (
                self._mtp.capture(engine.model_parts[0], groups, expected_version)
                if self._mtp is not None else contextlib.nullcontext()
            )
            microbatch_count = sum(map(len, microbatch_groups))
            with (
                capture as draft_taps,
                phase("trainer.forward_backward", policy_version=expected_version, microbatch_count=microbatch_count),
                _tail_cache_guard(
                    engine,
                    self._config.resources.trainer_tail_cache_release_free_fraction,
                    expected_version,
                    microbatch_count,
                    metrics,
                ),
            ):
                fb_result = engine.forward_backward(
                    microbatch_groups=microbatch_groups,
                    global_loss_token_counts=batch.global_loss_token_counts,
                    global_routing_token_counts=batch.global_routing_token_counts,
                )
            metrics["compute/forward_backward_s"] = time.monotonic() - compute_start
            # Logprob ULP drain is part of the pre-commit extraction
            # transaction: it runs after forward_backward and before
            # optim_step, so a drain failure (including a step that stashed
            # no observation) propagates with the version un-advanced.
            if self._logprob_observer is not None:
                if self._plan.rl.parity.mode == "off":
                    metrics["diagnostics/logprob_ulp"] = self._logprob_observer.drain()
                else:
                    from titaninfra.rl.diagnostics.parity import drain_checked

                    metrics["diagnostics/logprob_ulp"] = drain_checked(
                        self._logprob_observer, expected_tokens=sum_token_count(batch.global_loss_token_counts)
                    )
            # Expert replay drain joins the same pre-commit extraction
            # transaction: the engine accumulated its counters during
            # forward_backward, the bounded drain resets them, and a drain
            # failure propagates with the version un-advanced.
            self._extract_expert_replay_metrics(batch, metrics)
            # Everything below converts upstream signals into the manifest
            # BEFORE the optimizer commits: an extraction failure here
            # propagates with the version un-advanced and the batch released.
            lr_metrics = self._current_lr_metrics()
            if fb_result is not None:
                loss = getattr(fb_result, "loss", None)
                if loss is not None:
                    metrics["loss"] = coerce_scalar(loss)
                    if metrics["loss"] is None:
                        nonfinite.append("loss")
                flops_raw = getattr(fb_result, "num_flops", None)
                if isinstance(flops_raw, (int, float)) and not isinstance(flops_raw, bool):
                    import math

                    if math.isfinite(flops_raw):
                        metrics["compute/local_num_flops"] = float(flops_raw)
                aggregated, nonfinite_keys, per_microbatch_keys = combine_microbatch_scalars(
                    getattr(fb_result, "loss_metrics", None) or ()
                )
                metrics.update(aggregated)
                metrics[PRENORMALIZED_KEYS_METRIC] = sorted(aggregated)
                nonfinite.extend(nonfinite_keys)
                if per_microbatch_keys:
                    metrics[PER_MICROBATCH_KEYS_METRIC] = per_microbatch_keys
                if getattr(engine, "builtin_mtp_metrics", None):
                    metrics.update(engine.builtin_mtp_metrics)
            self._extract_batch_metrics(batch, metrics, nonfinite)
            age_tokens = policy_age_loss_tokens(
                loss_by_version,
                trainer_version=expected_version,
                denominator=metrics.get("batch/num_loss_tokens"),
                mask_changed=self._config.algorithm.tis is not None,
            )
            if age_tokens is not None:
                metrics[LOSS_TOKENS_BY_POLICY_AGE] = age_tokens
            # The actor-critic write-back metrics were computed from the real
            # packed arrays before forward_backward; they join the manifest in
            # the same pre-commit extraction window. An undefined value (e.g.
            # explained variance over zero-variance returns) is None — never a
            # fabricated number — and is listed like the other non-finite
            # signals.
            for key, value in critic_metrics.items():
                metrics[key] = value
                if value is None:
                    nonfinite.append(key)
            for key, value in lr_metrics.items():
                coerced = coerce_scalar(value)
                metrics[key] = coerced
                if coerced is None:
                    nonfinite.append(key)
            if self._mtp is not None:
                draft_start = time.monotonic()
                with phase("trainer.mtp", policy_version=expected_version):
                    metrics.update(self._mtp.update(
                        engine.model_parts[0], microbatch_groups, draft_taps, expected_version
                    ))
                metrics["compute/mtp_s"] = time.monotonic() - draft_start
            ns_runtime = self._optim_step(engine, expected_version, metrics, nonfinite)
            metrics[NONFINITE_KEYS_METRIC] = sorted(set(nonfinite))
        finally:
            if batch is not None:
                await batcher.maybe_release_oldest_batch()
        self._extract_post_optimizer_metrics(ns_runtime, metrics)
        if self._logprob_observer is not None and self._plan.enabled:
            output = getattr(self, "monitoring_output", None)
            if output is not None:
                # The behavior policy may be older. Label the forward pass by
                # its trainer version, independently of the following export.
                output.state.setdefault("trainer_numerics", {})["loss"] = {
                    "trainer_version": expected_version,
                    "dtypes": self._logprob_observer.observed_dtypes,
                }
        if gae_evidence is not None:
            # Post-commit: only a committed update leaves an evidence record,
            # so a step-{N} record always belongs to a real optimizer update.
            self._persist_gae_evidence(self._version, gae_evidence)
        self._release_post_optimizer_cache(expected_version, metrics)
        return TrainStepResult(policy_version=self._version, metrics=metrics, lance_columns=columns)

    async def train_stream_with_metrics(
        self,
        batches: Sequence[Sequence[RolloutGroup]],
        expected_version: int,
    ) -> TrainStepResult:
        """Accumulate ordered groups and run exactly one optimizer update."""
        if not batches or not all(batches):
            raise ValueError("stream training requires one or more nonempty dispatches")
        await self.begin_stream(expected_version)
        try:
            for groups in batches:
                await self.accumulate_stream(groups, expected_version)
            return await self.finalize_stream(expected_version)
        except BaseException:
            if self._stream_update is not None and not self._stream_failed:
                await self.abort_stream(expected_version)
            raise

    def _require_no_open_stream(self) -> None:
        if self._stream_failed:
            raise TrainerStateError("stream training failed; restore a committed barrier")
        if self._stream_update is not None:
            raise TrainerStateError("finish or abort the open stream training update first")

    def _check_stream_version(self, expected_version: int) -> None:
        self._ensure_initialized()
        if self._stream_failed:
            raise TrainerStateError("stream training failed; restore a committed barrier")
        if expected_version != self._version:
            raise StaleVersionError(
                f"stream expected_version={expected_version} but the committed policy version is {self._version}"
            )

    def _active_stream(self, expected_version: int) -> StreamTrainingUpdate:
        self._check_stream_version(expected_version)
        update = self._stream_update
        if update is None or update.busy:
            raise TrainerStateError("stream training requires an open update with no active dispatch")
        return update

    def _agree_trainer_receipt(
        self, receipt: tuple[Any, ...], error: Exception | None = None, *, stage: str = "stream",
    ) -> None:
        """Fail all trainer ranks together before the next collective or weight transfer."""
        import torch.distributed as dist

        error_text = None if error is None else f"{type(error).__name__}: {error}"
        if dist.is_initialized() and dist.get_world_size() > 1:
            received = [None] * dist.get_world_size()
            dist.all_gather_object(received, (receipt, error_text))
            failures = [f"rank {rank}: {item[1]}" for rank, item in enumerate(received) if item[1]]
            if failures:
                raise TrainerStateError(f"{stage} receipt failed: {'; '.join(failures)}") from error
            if any(item[0] != receipt for item in received):
                raise TrainerStateError(f"trainer ranks disagree on the {stage} receipt")
        if error is not None:
            raise error

    async def begin_stream(self, expected_version: int) -> None:
        """Freeze the version and prepare one trainer gradient transaction."""
        self._check_stream_version(expected_version)
        self._require_no_open_stream()
        algorithm = self._config.algorithm
        if (
            algorithm.name != "grpo"
            or algorithm.loss_reduction != "token_mean"
            or algorithm.tis is not None
            or self._mtp is not None
            or self._config.generator.image_inputs
            or self._logprob_observer is not None
            or self._plan.rl.block_metrics
        ):
            raise TrainerStateError("stream training requires a single text GRPO token-mean objective")
        denominator = self._config.train.seq_len
        error = None
        try:
            _require_engine(self._engine).begin_update(denominator)
        except Exception as exc:
            error = exc
        try:
            self._agree_trainer_receipt(("begin", expected_version, denominator), error)
        except BaseException:
            self._discard_stream()
            raise
        self._stream_update = StreamTrainingUpdate(denominator)

    def get_dp_rank(self) -> int:
        self._ensure_initialized()
        return _dp_rank(self._engine)

    def packed_stream_options(self) -> dict[str, Any]:
        """Report the initialized rank layout and packer options to the driver."""
        self._ensure_initialized()
        if self._config.generator.image_inputs:
            raise TrainerStateError("global stream packing requires text inputs")
        if (
            self._config.balance_packed_rows
            or self._config.packed_trim_alignment is not None
            or self._plan.rl.packed_extent_shadow
        ):
            raise TrainerStateError("global stream packing requires balancing, trimming and extent shadow off")
        if self._batcher_kwargs is None:
            raise TrainerStateError("trainer batcher configuration is unavailable")
        return {
            "batcher_kwargs": {
                **self._batcher_kwargs,
                "pad_id": self._batcher.pad_id,
                "hf_assets_path": None,
            },
            "pp_degree": self._config.model.pp,
            "dp_shard": self._config.model.dp_shard,
            "spread_sparse": (
                self._config.max_num_documents == 1 and self._config.model.dp_replicate == 2
            ),
        }

    async def accumulate_stream(
        self, groups: Sequence[RolloutGroup], expected_version: int,
    ) -> dict[str, Any]:
        """Pack and consume a broadcast rollout dispatch on the local rank."""
        return await self._accumulate_stream(expected_version, groups=groups)

    async def accumulate_packed_stream(
        self, packed: PackedRankBatch, expected_version: int,
    ) -> dict[str, Any]:
        """Consume this rank's remotely packed DP column in the same update."""
        return await self._accumulate_stream(expected_version, packed=packed)

    def _validate_packed_stream_column(
        self, packed: PackedRankBatch, expected_version: int, batch_index: int,
    ) -> None:
        from titaninfra.rl.services.group_packing import validate_packed_rank_batch

        options = self.packed_stream_options()["batcher_kwargs"]
        manifest = packed.manifest
        if (
            type(manifest.update_key) is not int
            or manifest.update_key != expected_version
            or type(manifest.batch_index) is not int
            or manifest.batch_index != batch_index
        ):
            raise TrainerStateError("packed dispatch does not belong to the open stream update")
        if (
            len(manifest.packed_group_ids) != len(manifest.group_ids)
            or set(manifest.packed_group_ids) != set(manifest.group_ids)
        ):
            raise TrainerStateError("packed dispatch does not contain the admitted groups")
        if (
            getattr(self._engine, "_forward_backward_accelerator_graph_enabled", False)
            and not getattr(self._engine, "_accelerator_graph_per_microbatch_group_enabled", False)
            and len(packed.microbatch_groups) != 1
        ):
            raise TrainerStateError("RL all_groups graph replay requires one packed group. Use per_group or off.")
        validate_packed_rank_batch(
            packed,
            dp_rank=self.get_dp_rank(),
            dp_degree=options["dp_degree"],
            num_pp_microbatches=options["num_pp_microbatches"],
            slots_per_rank=options["num_tokens_per_microbatch_per_dp_rank"],
            expert_replay=options.get("expert_replay"),
        )

    async def _accumulate_stream(
        self, expected_version: int, *,
        groups: Sequence[RolloutGroup] = (),
        packed: PackedRankBatch | None = None,
    ) -> dict[str, Any]:
        update = self._active_stream(expected_version)
        engine = _require_engine(self._engine)
        update.busy = True
        batcher = batch = None
        try:
            group_ids: tuple[str, ...] = ()
            behavior_versions: tuple[int, ...] = ()
            packed_manifest = None
            metrics: dict[str, Any] = {}
            error = None
            try:
                group_ids = (
                    tuple(group.group_id for group in groups) if packed is None else packed.manifest.group_ids
                )
                if len(set(group_ids)) != len(group_ids) or set(group_ids).intersection(update.group_ids):
                    raise TrainerStateError("duplicate rollout group in the open training update")
                if len(update.group_ids) + len(group_ids) > self._config.algorithm.num_prompts_per_step:
                    raise TrainerStateError("stream update exceeds num_prompts_per_step")
                if not group_ids:
                    raise TrainerStateError("stream dispatch requires at least one admitted group")
                max_age = getattr(self._config.schedule, "max_policy_age", 0)
                if packed is None:
                    behavior_versions = tuple(
                        _stream_behavior_version(group, expected_version, max_age) for group in groups
                    )
                    batcher = self._batcher_for_group_count(len(groups), fresh=True)
                    batch, loss_by_version = self._pack_training_groups(batcher, groups)
                    _, column = self._packed_rank_column(batch, expected_version, metrics)
                else:
                    behavior_versions = packed.manifest.behavior_versions
                    for group_id, version in zip(group_ids, behavior_versions, strict=True):
                        _check_stream_behavior_version(group_id, version, expected_version, max_age)
                    self._validate_packed_stream_column(packed, expected_version, len(update.batch_metrics))
                    packed_manifest = packed.manifest
                    loss_by_version = dict(packed_manifest.loss_tokens_by_behavior_version)
                    batch, column = packed, packed.microbatch_groups
                self._extract_batch_metrics(batch, metrics, [])
                age_tokens = policy_age_loss_tokens(
                    loss_by_version,
                    trainer_version=expected_version,
                    denominator=metrics.get("batch/num_loss_tokens"),
                )
                if age_tokens is not None:
                    metrics[LOSS_TOKENS_BY_POLICY_AGE] = age_tokens
                samples = self._training_sample_count(batch)
                if metrics.get("batch/num_loss_tokens", 0) <= 0:
                    raise TrainerStateError("stream dispatch has zero supervised tokens")
                if metrics.get("batch/num_routing_tokens", 0) <= 0:
                    raise TrainerStateError("stream dispatch has zero routing tokens")
                microbatch_groups = [
                    [microbatch.preprocess_images() for microbatch in group] for group in column
                ]
                threshold = self._config.resources.trainer_cache_release_free_fraction
                if expected_version > 0 and threshold is not None and not update.batch_metrics:
                    metrics.update(_check_trainer_cache(threshold))
            except Exception as exc:
                error = exc
            receipt = (
                "accumulate", expected_version, len(update.batch_metrics), group_ids, behavior_versions,
                metrics.get("batch/num_loss_tokens"), metrics.get("batch/num_routing_tokens"),
                metrics.get("batch/num_groups"),
                metrics.get(LOSS_TOKENS_BY_POLICY_AGE),
                packed_manifest,
            )
            self._agree_trainer_receipt(receipt, error)
            started = time.monotonic()
            microbatch_count = sum(map(len, microbatch_groups))
            try:
                with (
                    phase(
                        "trainer.forward_backward",
                        policy_version=expected_version,
                        microbatch_count=microbatch_count,
                    ),
                    _tail_cache_guard(
                        engine,
                        self._config.resources.trainer_tail_cache_release_free_fraction,
                        expected_version,
                        microbatch_count,
                        metrics,
                    ),
                ):
                    result = engine.accumulate(
                        microbatch_groups=microbatch_groups,
                        global_routing_token_counts=batch.global_routing_token_counts,
                    )
            except BaseException:
                self._stream_failed = True
                raise
            metrics["compute/forward_backward_s"] = time.monotonic() - started
            error = None
            try:
                loss = coerce_scalar(result.loss)
                if loss is None:
                    raise TrainerStateError("stream dispatch has a nonfinite loss")
                flops = getattr(result, "num_flops", None)
                if isinstance(flops, (int, float)) and math.isfinite(flops):
                    metrics["compute/local_num_flops"] = float(flops)
                aggregated, nonfinite, _ = combine_microbatch_scalars(result.loss_metrics or ())
            except Exception as exc:
                error = exc
            finally:
                release_batcher, batcher = batcher, None
                try:
                    if release_batcher is not None:
                        await release_batcher.maybe_release_oldest_batch()
                except Exception as exc:
                    if error is None:
                        error = exc
            self._agree_trainer_receipt(("backward", *receipt), error)
            metrics["stream/group_ids"] = group_ids
            metrics["stream/behavior_versions"] = behavior_versions
            update.group_ids.extend(group_ids)
            update.batch_metrics.append(metrics)
            update.samples.append(samples)
            update.loss_sums.append(float(loss))
            update.loss_metrics.append(aggregated)
            update.nonfinite_keys.update(nonfinite)
            return {
                "group_ids": group_ids,
                "batch_index": len(update.batch_metrics) - 1,
                "loss_tokens": metrics["batch/num_loss_tokens"],
                "routing_tokens": metrics["batch/num_routing_tokens"],
            }
        except BaseException:
            if not self._stream_failed:
                self._discard_stream()
            raise
        finally:
            try:
                if batch is not None and batcher is not None:
                    await batcher.maybe_release_oldest_batch()
            finally:
                update.busy = False

    async def finalize_stream(self, expected_version: int) -> TrainStepResult:
        """Check every rank, normalize gradients and commit the open update."""
        update = self._active_stream(expected_version)
        engine = _require_engine(self._engine)
        error = None
        nonfinite = list(update.nonfinite_keys)
        try:
            if not update.group_ids or update.loss_token_count <= 0:
                raise TrainerStateError("cannot commit an empty stream update")
            metrics = update.merge_metrics()
            replay_drain = getattr(engine, "drain_expert_replay_metrics", None)
            if callable(replay_drain):
                replay = replay_drain()
                if not replay:
                    raise TrainerStateError("stream expert replay did not report consumed routes")
                metrics.update(replay)
                if "train_batch/num_training_samples" in metrics:
                    metrics["expert_replay/num_samples"] = metrics["train_batch/num_training_samples"]
            for key, value in self._current_lr_metrics().items():
                metrics[key] = coerce_scalar(value)
                if metrics[key] is None:
                    nonfinite.append(key)
            engine.finalize_gradients(update.loss_token_count)
        except Exception as exc:
            error = exc
        try:
            self._agree_trainer_receipt(
                ("finalize", expected_version, tuple(update.group_ids), update.loss_token_count), error,
            )
        except BaseException:
            self._discard_stream()
            raise
        try:
            ns_runtime = self._optim_step(engine, expected_version, metrics, nonfinite)
        except BaseException:
            if self._version != expected_version:
                engine.finish_update()
                self._stream_update = None
            else:
                self._stream_failed = True
            raise
        engine.finish_update()
        self._stream_update = None
        self._extract_post_optimizer_metrics(ns_runtime, metrics)
        self._release_post_optimizer_cache(expected_version, metrics)
        metrics[NONFINITE_KEYS_METRIC] = sorted(set(nonfinite))
        return TrainStepResult(policy_version=self._version, metrics=metrics)

    def _discard_stream(self) -> None:
        try:
            _require_engine(self._engine).abort_update()
        except BaseException:
            self._stream_failed = True
            raise
        else:
            self._stream_update = None

    async def abort_stream(self, expected_version: int) -> None:
        """Discard an uncommitted update after its last dispatch has joined."""
        self._check_stream_version(expected_version)
        if self._stream_update is not None:
            self._active_stream(expected_version)
            self._discard_stream()

    def _batcher_for_group_count(self, group_count: int, *, fresh: bool = False) -> Any:
        num_prompts = self._config.algorithm.num_prompts_per_step
        if not 1 <= group_count <= num_prompts:
            raise ValueError(
                f"train accepts 1 to num_prompts_per_step={num_prompts} groups, got {group_count}"
            )
        batcher = self._batcher
        if fresh or group_count < num_prompts:
            if self._batcher_kwargs is None:
                raise TrainerStateError("trainer batcher configuration is unavailable")
            batcher = self._batcher_factory(
                **{
                    **self._batcher_kwargs,
                    "num_prompts_per_train_step": group_count,
                }
            )
        return batcher

    def _pack_training_groups(
        self, batcher: Any, groups: Sequence[RolloutGroup]
    ) -> tuple[Any, dict[int, int] | None]:
        batch = None
        loss_by_version: dict[int, int] | None = {} if hasattr(batcher, "num_tokens_to_pack") else None
        for group in groups:
            converted = self._group_bridge(group, self._config.algorithm)
            if loss_by_version is not None:
                for sample in converted.training_samples:
                    if batcher.num_tokens_to_pack(sample) > batcher.seq_len:
                        continue  # The pinned Batcher drops these before constructing its denominator.
                    version = sample.min_policy_version
                    if type(version) is not int or version != sample.max_policy_version:
                        loss_by_version = None
                        break
                    loss_by_version[version] = loss_by_version.get(version, 0) + sample_loss_tokens(sample)
            batch, _trainable = batcher.add_training_samples(
                training_sample_group=converted
            )
        if batch is None:
            raise TrainerStateError(
                f"{len(groups)} group(s) did not complete one training batch: "
                "the in-process batcher was configured for exactly the "
                "number of admitted non-degenerate groups"
            )
        return batch, loss_by_version

    def _packed_rank_column(self, batch: Any, expected_version: int, metrics: dict[str, Any]) -> tuple[int, Any]:
        """Validate the shared grid and read this rank's ordered DP column."""
        # Check the replicated batch before reporting counters, old-policy
        # scoring or any training collective. Keep the original shapes.
        for name in ("global_loss_token_counts", "global_routing_token_counts"):
            receipt = getattr(batch, name)
            if hasattr(receipt, "shape"):
                single_objective_count(receipt, name)
        # The packed grid is [group][microbatch][dp_rank]
        # (upstream TrainerStepBatch.microbatch_groups). Each engine rank
        # consumes only its own dp column — the upstream controller slices
        # per rank before forward/backward — and only the selected leaves
        # are preprocessed; the batch token counts pass through verbatim.
        dp_rank = _dp_rank(self._engine)
        spread = (
            self._config.max_num_documents == 1
            and self._config.model.dp_replicate == 2
            and self._config.algorithm.name == "grpo"
            and self._config.algorithm.tis is None
        )
        grid = batch.microbatch_groups
        if self._batcher_kwargs is not None:
            _validate_packed_grid(grid, self._engine, self._batcher_kwargs)
        if spread:
            grid = [
                [_spread_sparse_row(row, dp_shard=self._config.model.dp_shard) for row in group]
                for group in grid
            ]
        if self._config.balance_packed_rows:
            from titaninfra.rl.diagnostics.packing_balance import balance_rows

            # Every rank already has the same grid. Only move whole leaves
            # before selecting the local column, including any R3 payload.
            if any(len(group) != 1 for group in grid):
                raise TrainerStateError("packed balancing requires one PP microbatch per group")
            rows, report = balance_rows((group[0] for group in grid), dp_shard=self._config.model.dp_shard)
            grid = [[row] for row in rows]
            metrics["packing/changed"] = int(report["changed"])
            for side in ("before", "after"):
                for axis, values in report[side].items():
                    for key in ("rank_total_tail", "replica_total_tail", "rank_microbatch_peak"):
                        metrics[f"packing/{side}/{axis}/{key}"] = values[key]
        alignment = getattr(self._config, "packed_trim_alignment", None)
        shadow_enabled = self._plan.rl.packed_extent_shadow and dp_rank == 0 and _trainer_rank() == 0
        trim_plans = [] if alignment is not None and shadow_enabled else None
        if alignment is not None or shadow_enabled:
            dp_degree = _dp_degree(self._engine)
            # VisionBatcher keys scatter metadata by renderer family.
            vision_family = (
                self._config.renderer.family if self._config.generator.image_inputs else self._config.model.family
            )
        if alignment is None:
            column_groups = [[row[dp_rank] for row in group] for group in grid]
        else:
            from titaninfra.rl.services.packed_trim import trim_rank_column

            trim_start = time.monotonic()
            column_groups, trim_metrics = trim_rank_column(
                grid, dp_rank=dp_rank, dp_degree=dp_degree,
                alignment=alignment, width=self._config.train.seq_len,
                expect_r3=self._config.algorithm.expert_replay.enabled,
                model_family=vision_family,
                global_loss_token_counts=batch.global_loss_token_counts,
                global_routing_token_counts=batch.global_routing_token_counts,
                shadow_plans=trim_plans,
            )
            metrics.update(trim_metrics)
            metrics["packing/trim_seconds"] = time.monotonic() - trim_start
        if shadow_enabled:
            model = self._config.model
            algorithm = self._config.algorithm
            logging_config = self._config.train.logging
            context = {
                "event": "packed_extent_shadow",
                "stage": "pre_forward",
                "schema_version": 1,
                "policy_version": expected_version,
                "run_id": logging_config.run_id,
                "attempt": logging_config.attempt,
                "model_family": model.family,
                "attention_backend": model.attn_backend,
                "algorithm": algorithm.name,
            }
            pending = getattr(self, "_packed_extent_shadow_future", None)
            if pending is not None and not pending.done():
                logger.info("%s", json.dumps({**context, "status": "skipped", "reason": "previous scan in flight"}))
            else:
                # When trimming is active, the background task holds receipts
                # only. The standalone shadow still reads the host grid.
                shadow_grid = grid if trim_plans is None else None

                def observe_extent() -> None:
                    try:
                        if (
                            algorithm.name != "grpo" or algorithm.tis is not None
                            or (model.tp, model.cp, model.pp) != (1, 1, 1)
                        ):
                            report = {"status": "unsupported", "reason": "requires GRPO without TIS and TP/CP/PP=1"}
                        elif trim_plans is not None:
                            from titaninfra.rl.diagnostics.packed_extent_adapter import (
                                summarize_validated_trim_plans,
                            )

                            report = summarize_validated_trim_plans(
                                trim_plans,
                                dp_degree=dp_degree,
                                ep_degree=model.ep,
                                alignment=algorithm.num_loss_chunks,
                            )
                            report["status"] = "planned"
                        else:
                            from titaninfra.rl.diagnostics.packed_extent_adapter import summarize_packed_grid

                            varlen = model.attn_backend == "varlen"
                            report = summarize_packed_grid(
                                shadow_grid,
                                dp_degree=dp_degree,
                                ep_degree=model.ep,
                                alignment=algorithm.num_loss_chunks,
                                max_context_length=seq_len if varlen else None,
                                max_num_documents=max_documents if varlen else None,
                                expect_r3=algorithm.expert_replay.enabled,
                                model_family=vision_family,
                            )
                            if not report["planned_rows"]:
                                report["status"] = "unsupported"
                            else:
                                report["status"] = "partial" if report["unsupported_rows"] else "planned"
                    except Exception as error:
                        report = {"status": "unsupported", "reason": f"host scan failed ({type(error).__name__})"}
                    logger.info("%s", json.dumps({**context, **report}, allow_nan=False))

                seq_len = self._config.train.seq_len
                max_documents = self._config.max_num_documents
                self._packed_extent_shadow_future = asyncio.get_running_loop().run_in_executor(None, observe_extent)
        return dp_rank, column_groups

    def _optim_step(
        self, engine: TrainingEngine, expected_version: int, metrics: dict[str, Any], nonfinite: list[str],
    ) -> Any:
        """Run the single optimizer update for either training path."""
        optimizer_start = time.monotonic()
        probe = self._muon_expert_probe
        runtime_scope = contextlib.nullcontext()
        if self._plan.rl.inkling2_muon_runtime_probe:
            from titaninfra.optimizers.muon import observe_muon_ns_runtime

            runtime_scope = observe_muon_ns_runtime()
        with (
            phase("trainer.optimizer", policy_version=expected_version),
            probe.observe() if probe is not None else contextlib.nullcontext(),
            runtime_scope as ns_runtime,
        ):
            grad_norm_raw = engine.optim_step()
        metrics["compute/optimizer_s"] = time.monotonic() - optimizer_start
        compute_seconds = (
            metrics["compute/forward_backward_s"] + metrics["compute/optimizer_s"] + metrics.get("compute/mtp_s", 0)
        )
        if compute_seconds and metrics.get("batch/num_routing_tokens"):
            metrics["compute/tokens_per_second"] = metrics["batch/num_routing_tokens"] / compute_seconds
        completed = engine.num_completed_steps
        if completed != expected_version + 1:
            raise TrainerStateError(
                f"engine completed {completed} steps, expected "
                f"{expected_version + 1}; the optimizer-step contract is violated"
            )
        if self._mtp is not None:
            metrics["mtp/version"] = self._mtp.commit(completed)
        self._version = completed
        try:
            grad_norm = coerce_scalar(grad_norm_raw)
        except TypeError as exc:
            raise TrainerStateError(
                f"optimizer step committed policy_version {engine.num_completed_steps} but the "
                f"grad norm could not be converted to a JSON-safe scalar: {exc}"
            ) from exc
        metrics["grad_norm"] = grad_norm
        if grad_norm is None:
            nonfinite.append("grad_norm")
        return ns_runtime

    def _extract_post_optimizer_metrics(self, ns_runtime: Any, metrics: dict[str, Any]) -> None:
        if ns_runtime is not None:
            metrics["diagnostics/muon_ns_runtime"] = json.dumps(
                {"rank": _trainer_rank(), "version": self._version, **ns_runtime}, sort_keys=True
            )
        if self._muon_expert_probe is not None:
            metrics.update(self._muon_expert_probe.require_complete())

    def _release_post_optimizer_cache(self, expected_version: int, metrics: dict[str, Any]) -> None:
        # Disjoint trainers can still need fresh segments for the publisher's
        # collectives. A pre-forward check cannot see this step's cached blocks.
        resources = self._config.resources
        threshold = (
            resources.trainer_post_step_cache_release_free_fraction
            if isinstance(resources, DisjointGPUConfig)
            else None
        )
        if expected_version > 0 and threshold is not None:
            values = _check_trainer_cache(threshold)
            metrics.update({
                key.replace("memory/cache_", "memory/post_step_cache_"): value
                for key, value in values.items()
            })

    def _current_lr_metrics(self) -> Mapping[str, Any]:
        """The learning rates the upcoming optimizer update will actually use.

        Read before ``engine.optim_step()``: the LR scheduler advances inside
        the optimizer step (upstream torchtitan RL ``Trainer.optim_step``
        contract), so reading afterwards would report the NEXT step's LRs.
        Engines without an LR-scheduler container expose no lr signal at all:
        the manifest carries no ``lr/*`` keys rather than fabricated ones.
        """
        optim = getattr(self._engine, "optim", None)
        schedulers = getattr(optim, "lr_schedulers", None)
        get_metrics = getattr(schedulers, "get_metrics", None)
        if not callable(get_metrics):
            return {}
        values = get_metrics()
        if not isinstance(values, Mapping):
            raise TrainerStateError(
                "engine.optim.lr_schedulers.get_metrics() must return a mapping of "
                f"lr keys to values, got {type(values).__name__}"
            )
        return values

    def _extract_expert_replay_metrics(self, batch: Any, metrics: dict[str, Any]) -> None:
        """Merge the engine's bounded expert-replay drain into the manifest.

        Only engines built for expert replay expose
        ``drain_expert_replay_metrics`` (the mixin defines it; the legacy
        disabled engine never does), so the disabled manifest gains no
        ``expert_replay/*`` keys at all. The drain returns one snapshot and
        resets — a bounded, single-use-per-step interface; an empty snapshot
        adds nothing. The sample count is the real upstream
        ``train_batch/num_training_samples`` batch metric, never fabricated:
        a batch serving no such metric simply carries no
        ``expert_replay/num_samples`` key.
        """
        drain = getattr(self._engine, "drain_expert_replay_metrics", None)
        if not callable(drain):
            return
        drained = drain()
        if not drained:
            return
        num_samples = self._training_sample_count(batch)
        if num_samples is not None:
            metrics["expert_replay/num_samples"] = num_samples
        metrics.update(drained)

    @staticmethod
    def _training_sample_count(batch: Any) -> int | None:
        """The real upstream per-batch training-sample count, else ``None``."""
        for record in getattr(batch, "metrics", None) or ():
            if getattr(record, "key", None) != "train_batch/num_training_samples":
                continue
            value = getattr(record, "value", None)
            count = coerce_scalar(getattr(value, "value", value))
            if count is None:
                return None
            return int(count)
        return None

    def _extract_batch_metrics(
        self, batch: Any, metrics: dict[str, Any], nonfinite: list[str]
    ) -> None:
        """Safely-readable batch statistics, merged into ``metrics`` in place.

        Only surfaces that exist and convert cleanly contribute keys: the
        packed group count, the global loss/routing token counters (summed),
        and the batch's own ``metrics`` records under their original keys
        (a Mean partial reports ``value``/``count``; any other value object
        reports its ``value`` verbatim). Non-finite values become ``None``
        and are listed; unreadable counters are omitted, never invented.
        """
        grid = getattr(batch, "microbatch_groups", None)
        if grid is not None:
            metrics["batch/num_groups"] = len(grid)
        for attr, key in (
            ("global_loss_token_counts", "batch/num_loss_tokens"),
            ("global_routing_token_counts", "batch/num_routing_tokens"),
        ):
            count = sum_token_count(getattr(batch, attr, None))
            if count is not None:
                metrics[key] = count
        for record in getattr(batch, "metrics", None) or ():
            key = getattr(record, "key", None)
            if not isinstance(key, str):
                continue  # not a metric-shaped record; nothing safe to report
            value = getattr(record, "value", None)
            if hasattr(value, "count") and hasattr(value, "value"):
                # Mean partial: value is the summed observations.
                total = coerce_scalar(value.value)
                count = coerce_scalar(value.count)
                coerced = total / count if total is not None and count else None
            elif hasattr(value, "value"):
                coerced = coerce_scalar(value.value)
            else:
                coerced = coerce_scalar(value)
            metrics[key] = coerced
            if coerced is None:
                nonfinite.append(key)

    def _run_gae_value_writeback(
        self, microbatch_groups: list[Any], batch: Any, *, record_evidence: bool
    ) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
        """Value pre-pass + per-sample GAE write-back for the actor-critic arm.

        One no-grad ``engine.forward_values`` call over the exact
        preprocessed microbatch objects, then per microbatch the packed
        ``advantages``/``returns``/``old_values`` tensors are overwritten in
        place with the per-sample GAE outputs (``CriticConfig.gae_gamma`` /
        ``gae_lambda``; the normalization switch and epsilon come from
        ``PPOConfig.normalize_advantage`` / ``advantage_epsilon`` — the
        ``CriticConfig`` deliberately carries no normalize knobs). Returns the
        critic metrics computed from the real write-back arrays
        (``critic/explained_variance``; ``None`` when the returns have zero
        variance) plus the per-span evidence records when ``record_evidence``
        is set (``diagnostics.record_gae_evidence``); the scalar metrics are
        always computed, only the heavy npz evidence is opt-in. Every failure —
        a missing engine seam, non-finite values (checked after the float32
        cast), span corruption, an empty stream or a BEHAVIOR-free sample —
        raises before the training forward runs.
        """
        forward_values = getattr(self._engine, "forward_values", None)
        if not callable(forward_values):
            raise TrainerStateError(
                "the actor-critic (gae) arm requires a training engine exposing "
                "forward_values (ActorCriticTrainingEngine); got "
                f"{type(self._engine).__name__}"
            )
        values_groups = forward_values(
            microbatch_groups=microbatch_groups,
            global_routing_token_counts=batch.global_routing_token_counts,
        )
        stats: dict[str, Any] = {}
        if len(values_groups) != len(microbatch_groups):
            raise TrainerStateError(
                "engine.forward_values must return one value list per "
                f"microbatch group: got {len(values_groups)} for "
                f"{len(microbatch_groups)} groups"
            )
        evidence: list[dict[str, Any]] | None = [] if record_evidence else None
        for group, values_group in zip(microbatch_groups, values_groups, strict=True):
            if len(values_group) != len(group):
                raise TrainerStateError(
                    "engine.forward_values must return one value tensor per "
                    f"microbatch: got {len(values_group)} for {len(group)} "
                    "microbatches in one group"
                )
            for microbatch, values in zip(group, values_group, strict=True):
                self._writeback_microbatch_gae(microbatch, values, stats, evidence)
        num_positions = stats.get("num_positions", 0)
        explained_variance: float | None = None
        if num_positions:
            mean_err = stats["sum_err"] / num_positions
            mean_ret = stats["sum_ret"] / num_positions
            var_err = stats["sum_err2"] / num_positions - mean_err * mean_err
            var_ret = stats["sum_ret2"] / num_positions - mean_ret * mean_ret
            if var_ret > 0:
                explained_variance = float(1.0 - var_err / var_ret)
        return {"critic/explained_variance": explained_variance}, evidence

    def _writeback_microbatch_gae(
        self,
        microbatch: Any,
        values: Any,
        stats: dict[str, Any],
        evidence: list[dict[str, Any]] | None = None,
    ) -> None:
        """Overwrite one packed microbatch's GAE targets in place.

        Packed row ``i`` of a span describes sample position ``i + 1`` (the
        upstream shift), so the continuous GAE stream of one sample is
        ``[position 0 (prompt), *span rows]``: the episode reward and the
        loss mask ride the same shift, position 0 contributes a zero reward,
        an all-False mask entry and an unused value. The GAE outputs are
        written back shifted by the same convention. Behavior values are cast
        to float32 BEFORE the finite check (a float64 value can be finite yet
        overflow the float32 packing dtype), and span corruption (out of
        bounds, overlapping, empty) fails loudly.
        """
        import numpy as np
        import torch

        from titaninfra.rl.services.actor_critic.batcher import (
            ActorCriticTrainingMicrobatch,
        )

        if not isinstance(microbatch, ActorCriticTrainingMicrobatch):
            raise TypeError(
                "the actor-critic (gae) arm requires ActorCriticTrainingMicrobatch "
                "records from the ActorCriticBatcher (packed value fields and "
                f"sample spans), got {type(microbatch).__name__}"
            )
        algorithm = self._config.algorithm
        critic = _gae_critic(algorithm)
        from titaninfra.rl.algorithms.gae import compute_gae

        num_tokens = microbatch.input.numel()
        if not isinstance(values, torch.Tensor):
            raise ValueError(
                "engine.forward_values must return torch tensors, got "
                f"{type(values).__name__}"
            )
        values_f32 = values.detach().to(device="cpu", dtype=torch.float32)
        if values_f32.shape != (num_tokens,):
            raise ValueError(
                "engine.forward_values must return one value per packed token: "
                f"got shape {tuple(values_f32.shape)} for {num_tokens} tokens"
            )
        values_np = values_f32.numpy()
        if not bool(np.isfinite(values_np).all()):
            raise ValueError(
                "behavior values must be finite in the float32 packing dtype "
                "before the GAE write-back"
            )
        rewards = microbatch.rewards.numpy()
        loss_mask = microbatch.loss_mask.numpy()
        cursor = 0
        for span_index, span in enumerate(microbatch.sample_spans):
            start, rows = int(span.start), int(span.num_tokens)
            if rows < 1:
                raise ValueError(
                    f"sample span {span_index} is an empty stream "
                    f"(num_tokens={rows}): every actor-critic sample carries "
                    "at least one packed row"
                )
            if start < cursor or start + rows > num_tokens:
                raise ValueError(
                    f"sample span {span_index} (start={start}, num_tokens={rows}) "
                    f"is corrupt: spans must ascend without overlap inside the "
                    f"{num_tokens} packed rows"
                )
            cursor = start + rows
            length = rows + 1
            rewards_stream = np.zeros(length, dtype=np.float64)
            rewards_stream[1:] = rewards[start : start + rows]
            mask_stream = np.zeros(length, dtype=np.bool_)
            mask_stream[1:] = loss_mask[start : start + rows]
            values_stream = np.zeros(length, dtype=np.float64)
            values_stream[1:] = values_np[start : start + rows]
            gae = compute_gae(
                rewards_stream,
                values_stream,
                response_mask=mask_stream,
                terminated=bool(span.terminated),
                gamma=critic.gae_gamma,
                lam=critic.gae_lambda,
                normalize=algorithm.normalize_advantage,
                epsilon=algorithm.advantage_epsilon,
            )
            # The recursion runs in float64 but the packing dtype is float32:
            # finite inputs can still overflow the packing range (large
            # rewards/values accumulate), so all three outputs are checked
            # AFTER the cast and BEFORE any tensor is overwritten.
            advantages_f32 = gae.advantages[1:].astype(np.float32)
            returns_f32 = gae.returns[1:].astype(np.float32)
            old_values_f32 = gae.old_values[1:].astype(np.float32)
            if not (
                bool(np.isfinite(advantages_f32).all())
                and bool(np.isfinite(returns_f32).all())
                and bool(np.isfinite(old_values_f32).all())
            ):
                raise ValueError(
                    f"GAE outputs for sample span {span_index} are non-finite "
                    "in the float32 packing dtype (the float64 recursion "
                    "overflowed the packing range); check reward/value "
                    "magnitudes and gamma/lambda"
                )
            microbatch.advantages[start : start + rows] = torch.from_numpy(advantages_f32)
            microbatch.returns[start : start + rows] = torch.from_numpy(returns_f32)
            microbatch.old_values[start : start + rows] = torch.from_numpy(old_values_f32)
            if evidence is not None:
                # Compact per-span diagnostic record (stream-aligned, position
                # 0 included): the acceptance verifier recomputes GAE for
                # EVERY update from these pre-update values plus the raw
                # rewards — training diagnostics only, never DCP state and
                # never an algorithm input.
                stream_tokens = torch.cat(
                    (microbatch.input[start : start + 1], microbatch.labels[start : start + rows])
                )
                evidence.append(
                    {
                        "tokens": stream_tokens.numpy().astype(np.int64),
                        "terminated": bool(span.terminated),
                        "reward": float(rewards_stream[-1]),
                        "values": values_stream.astype(np.float32),
                        "returns": gae.returns.astype(np.float32),
                        "advantages": gae.advantages.astype(np.float32),
                        "mask": mask_stream,
                    }
                )
            masked_returns = gae.returns[mask_stream]
            masked_errors = masked_returns - gae.old_values[mask_stream]
            stats["num_positions"] = stats.get("num_positions", 0) + int(
                masked_returns.size
            )
            stats["sum_err"] = stats.get("sum_err", 0.0) + float(masked_errors.sum())
            stats["sum_err2"] = stats.get("sum_err2", 0.0) + float(
                (masked_errors * masked_errors).sum()
            )
            stats["sum_ret"] = stats.get("sum_ret", 0.0) + float(masked_returns.sum())
            stats["sum_ret2"] = stats.get("sum_ret2", 0.0) + float(
                (masked_returns * masked_returns).sum()
            )

    def _persist_gae_evidence(self, version: int, records: list[dict[str, Any]]) -> None:
        """Persist one committed update's per-rank GAE evidence record.

        One compressed ``step-{version}-rank-{rank}.npz`` under
        ``{ckpt_root}/gae_evidence/`` (temp file + ``os.replace``), carrying
        the span identities (SHA-256 over the int64 stream tokens), the
        pre-update behavior values and the written-back GAE targets, all
        stream-aligned. Diagnostics only: the file is never DCP state and
        never read back by training. The records grow O(tokens) per admitted
        sample per update — negligible for the acceptance recipes; future
        long-sequence/long-run recipes must budget the ``gae_evidence/``
        disk growth explicitly. A persistence failure happens AFTER the
        optimizer commit, so it raises :class:`TrainerStateError` naming the
        committed version — the transaction state stays knowable.
        """
        import hashlib
        import os
        import tempfile

        import numpy as np

        try:
            offsets = [0]
            tokens: list[Any] = []
            values: list[Any] = []
            returns: list[Any] = []
            advantages: list[Any] = []
            mask: list[Any] = []
            num_tokens: list[int] = []
            terminated: list[bool] = []
            rewards: list[float] = []
            digests: list[str] = []
            for record in records:
                stream = np.asarray(record["tokens"], dtype=np.int64)
                offsets.append(offsets[-1] + stream.shape[0])
                tokens.append(stream)
                values.append(np.asarray(record["values"], dtype=np.float32))
                returns.append(np.asarray(record["returns"], dtype=np.float32))
                advantages.append(np.asarray(record["advantages"], dtype=np.float32))
                mask.append(np.asarray(record["mask"], dtype=bool))
                num_tokens.append(int(stream.shape[0]) - 1)
                terminated.append(bool(record["terminated"]))
                rewards.append(float(record["reward"]))
                digests.append(hashlib.sha256(stream.tobytes()).hexdigest())
            train = self._config.train
            directory = Path(train.dump_folder) / train.ckpt_subdir / "gae_evidence"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"step-{version}-rank-{_trainer_rank()}.npz"
            payload = {
                "schema_version": np.int64(1),
                "version": np.int64(version),
                "rank": np.int64(_trainer_rank()),
                "num_spans": np.int64(len(records)),
                "span_offsets": np.asarray(offsets, dtype=np.int64),
                "span_num_tokens": np.asarray(num_tokens, dtype=np.int64),
                "span_terminated": np.asarray(terminated, dtype=bool),
                "span_reward": np.asarray(rewards, dtype=np.float64),
                "span_token_sha256": np.asarray(digests, dtype="S64"),
                "stream_tokens": (
                    np.concatenate(tokens) if tokens else np.zeros(0, dtype=np.int64)
                ),
                "values": np.concatenate(values) if values else np.zeros(0, dtype=np.float32),
                "returns": np.concatenate(returns) if returns else np.zeros(0, dtype=np.float32),
                "advantages": (
                    np.concatenate(advantages) if advantages else np.zeros(0, dtype=np.float32)
                ),
                "mask": np.concatenate(mask) if mask else np.zeros(0, dtype=bool),
            }
            tmp_name: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=directory,
                    prefix=f"{path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    tmp_name = handle.name
                    np.savez_compressed(handle, **payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_name, path)
            except BaseException:
                if tmp_name is not None:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                raise
        except Exception as exc:
            raise TrainerStateError(
                f"optimizer step committed policy_version {version} but persisting "
                f"the actor-critic GAE evidence record failed: {exc}"
            ) from exc

    async def save_checkpoint(
        self, state: Mapping[str, Any], *, optimizer_updated: bool = True, force: bool = False
    ) -> bool:
        """Serialize checkpoint work against close and other save requests."""
        async with self._checkpoint_lifecycle_lock:
            return await self._save_checkpoint_locked(
                state, optimizer_updated=optimizer_updated, force=force
            )

    async def _save_checkpoint_locked(
        self, state: Mapping[str, Any], *, optimizer_updated: bool = True, force: bool = False
    ) -> bool:
        """Mirror every commit and return whether this version has a durable barrier.

        All ranks save full training state on due updates. Rank zero writes
        the sidecar after DCP succeeds. A forced final empty draw also
        persists the last published policy if its DCP is still outstanding.
        """
        self._ensure_initialized()
        self._require_no_open_stream()
        if not isinstance(state, Mapping):
            raise TypeError(
                f"save_checkpoint state must be a Mapping, got {type(state).__name__}"
            )
        payload = dict(state)
        for option, value in _optimizer_bindings(self._config).items():
            payload.setdefault(option, value)
        if self._config.deterministic_training:
            payload["deterministic_training_seed"] = self._config.train.seed
        if getattr(self._config, _FLEX_DYNAMIC_KEY, False):
            payload.setdefault(_FLEX_DYNAMIC_KEY, True)
        if getattr(self._config, _PRE_W2_KEY, False):
            payload.setdefault(_PRE_W2_KEY, True)
        _check_training_determinism(self._config, payload)
        length_penalty = _checkpoint_length_penalty(self._config)
        if length_penalty is not None:
            payload.setdefault(_LENGTH_PENALTY_KEY, length_penalty)
        _check_checkpoint_length_penalty(length_penalty, payload, "requested checkpoint state")
        if length_penalty is not None:
            # Use the config's independent dictionary in the committed state.
            payload[_LENGTH_PENALTY_KEY] = length_penalty
        previous_state = self._joint_state
        if previous_state is not None:
            _check_bound_optimizer(payload, previous_state)
        if previous_state is not None and (
            previous_state.get("policy_version", 0) > 0 or _FLEX_DYNAMIC_KEY in previous_state
        ):
            _check_flex_dynamic(self._config, previous_state)
        if previous_state is not None and (
            previous_state.get("policy_version", 0) > 0 or _PRE_W2_KEY in previous_state
        ):
            _check_checkpoint_opt_in(self._config, previous_state, _PRE_W2_KEY)
        match_export_dtypes = _match_hf_export_dtypes(self._config)
        if _HF_EXPORT_DTYPES_KEY in payload:
            _check_checkpoint_hf_export_dtypes(match_export_dtypes, payload, "requested checkpoint state")
        if previous_state is not None and (
            previous_state.get("policy_version", 0) > 0 or _HF_EXPORT_DTYPES_KEY in previous_state
        ):
            _check_checkpoint_hf_export_dtypes(match_export_dtypes, previous_state, "previous checkpoint state")
        if match_export_dtypes:
            payload[_HF_EXPORT_DTYPES_KEY] = True
        renderer_effort = _checkpoint_renderer_effort(self._config)
        if _RENDERER_EFFORT_KEY in payload:
            _check_checkpoint_renderer_effort(self._config, payload, "requested checkpoint state")
        if previous_state is not None and (
            previous_state.get("policy_version", 0) > 0 or _RENDERER_EFFORT_KEY in previous_state
        ):
            _check_checkpoint_renderer_effort(
                self._config, previous_state, "previous checkpoint state", allow_legacy=True
            )
        if previous_state is not None and (
            previous_state.get("policy_version", 0) > 0 or _LENGTH_PENALTY_KEY in previous_state
        ):
            _check_checkpoint_length_penalty(length_penalty, previous_state, "previous checkpoint state")
        if self._mtp is not None:
            payload["inkling2_mtp"] = self._mtp.receipt(self._version)
        elif "inkling2_mtp" in payload:
            raise TrainerStateError("cannot checkpoint a draft receipt without the draft trainer")
        if self._vocab_override:
            payload["vocab_override"] = self._vocab_override
        if self._task_pair_digest is not None:
            payload["task_pair_digest"] = self._task_pair_digest
        # Monarch's save endpoint accepts only state and optimizer_updated.
        force = payload.pop("_force_checkpoint", False) or force
        logging = self._config.train.logging
        save_weights = getattr(logging, "save_weights", True)
        if force and not save_weights:
            raise TrainerStateError("force_checkpoint conflicts with logging.save_weights=False")
        if logging.run_id is not None and logging.attempt is not None:
            payload["logging_lineage"] = {
                "run_id": logging.run_id,
                "attempt": logging.attempt,
                "wandb_run_id": self._config.train.wandb_run_id,
            }
        _validate_joint_state_shape(payload)
        sampling = _candidate_sampling(self._config)
        payload.pop("consecutive_empty", None)
        if sampling is not None:
            payload.setdefault(_CANDIDATE_KEY, sampling)
            _check_candidate_binding(sampling, payload)
            payload[_CANDIDATE_KEY] = sampling
            payload["totals"] = dict(payload["totals"])
            _check_candidate_commit(sampling, payload, previous_state, updated=optimizer_updated)
        else:
            _check_candidate_binding(None, payload)
            if previous_state is not None:
                _check_candidate_binding(None, previous_state)
        try:
            json.dumps(payload)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"committed-barrier state must be JSON-serializable: {exc}"
            ) from exc
        engine = _require_engine(self._engine)
        policy_version = payload["policy_version"]
        if policy_version != self._version or policy_version != engine.num_completed_steps:
            raise TrainerStateError(
                f"committed-barrier policy_version={policy_version} does not match the "
                f"committed version {self._version} (engine steps "
                f"{engine.num_completed_steps})"
            )
        bound = self._task_pair_digest is not None or self._mtp is not None
        verify_files = bound or any(key in payload for key in DIST_MUON_KEYS)
        if policy_version > 0 and not optimizer_updated:
            # A draw without an update has no new publish in its journal.
            # Retain the policy's evidence while advancing the controller
            # state (including the async queue), even without a draft.
            if previous_state is None or previous_state.get("policy_version") != policy_version:
                raise TrainerStateError("empty checkpoint refresh requires the same committed policy version")
            if previous_state.get("inkling2_mtp") != payload.get("inkling2_mtp"):
                raise TrainerStateError("draft changed on an empty checkpoint refresh")
            for field in _PUBLICATION_FIELDS:
                if payload.get(field) is None and field in previous_state:
                    payload[field] = previous_state[field]
            if verify_files or any(payload.get(field) is not None for field in _PUBLICATION_FIELDS):
                _check_publication(payload, previous_state, policy_version)
        elif policy_version > 0 and verify_files:
            # A new bound update must be readable by the same restore path
            # before it replaces the in-memory mirror or starts a DCP write.
            _check_publication(payload, payload, policy_version)
        if self._draft_binding is not None and policy_version > 0:
            self._draft_binding.validate_barrier(payload, len(self._generator_configs))
        elif isinstance(payload.get("weight_receipt"), Mapping) and "draft_export" in payload["weight_receipt"]:
            raise TrainerStateError("online draft receipt requires online serving")
        step_dir = _checkpoint_root(self._config) / f"step-{policy_version}"
        sidecar = step_dir / _SIDECAR_NAME
        # The last finite draw may carry no update. Preserve its cursor together
        # with the previous publication, without inventing another optimizer step.
        flush_previous = (
            force and not optimizer_updated and policy_version > 0 and not sidecar.is_file()
        )
        if flush_previous and step_dir.exists():
            raise TrainerStateError("cannot finalize an incomplete checkpoint on an empty draw")
        write_dcp = optimizer_updated or flush_previous
        if not save_weights:
            durable = False
        elif write_dcp:
            manager = getattr(engine, "checkpointer", None)
            due = policy_version % self._config.train.ckpt_interval == 0 or (
                policy_version == 1 and getattr(manager, "enable_first_step_checkpoint", False)
            )
            durable = due or force
        else:
            durable = policy_version > 0 and (sidecar.is_file() or (step_dir / ".metadata").is_file())
        check_cursor = sampling is not None or (
            not bound and isinstance(getattr(self._config, "schedule", None), SyncConfig)
        )
        if check_cursor:
            reference = payload if optimizer_updated else previous_state
            if reference is None:
                raise TrainerStateError("synchronous checkpoint requires a previous committed state")
            _check_plain_sync_cursor(self._config, payload, reference, physical_step=policy_version)
            if durable and not write_dcp:
                physical = self._plain_sync_durable_state
                if physical is None:
                    raise TrainerStateError("synchronous checkpoint refresh lacks a committed physical mirror")
                _check_plain_sync_cursor(self._config, payload, physical, physical_step=policy_version)
                # Only the sidecar writer reads the previous file. Other ranks
                # could otherwise race with its atomic replacement.
                if _trainer_rank() == 0:
                    try:
                        disk = json.loads(sidecar.read_text(encoding="utf-8"))
                    except (OSError, ValueError) as exc:
                        raise TrainerStateError("synchronous checkpoint refresh lacks a readable sidecar") from exc
                    if not isinstance(disk, dict):
                        raise TrainerStateError("synchronous checkpoint sidecar must be a JSON object")
                    _check_plain_sync_cursor(self._config, disk, physical, physical_step=policy_version)
                    if _sync_cursor_snapshot(disk) != _sync_cursor_snapshot(reference):
                        raise TrainerStateError("synchronous checkpoint sidecar changed before refresh")
        on_disk_bound = False
        if durable:
            _check_flex_dynamic_on_disk(self._config, sidecar)
            _check_opt_in_on_disk(self._config, sidecar, _PRE_W2_KEY, bind_optimizer=True)
            _check_sampling_rewrite(sidecar, length_penalty, sampling)
            _check_hf_export_dtypes_on_disk(sidecar, match_export_dtypes)
            if renderer_effort is not None:
                on_disk_bound = _check_renderer_effort_on_disk(self._config, sidecar)
                if (
                    not write_dcp
                    and previous_state is not None
                    and previous_state.get("policy_version") == policy_version
                    and on_disk_bound != (_RENDERER_EFFORT_KEY in previous_state)
                ):
                    raise TrainerStateError("renderer_effort presence changed before an empty checkpoint refresh")
        # Empty draws preserve the binding of the current policy, including
        # between DCP writes. A legacy sidecar must still match its unbound mirror.
        keep_effort = on_disk_bound if durable else (
            previous_state is not None and _RENDERER_EFFORT_KEY in previous_state
        )
        if renderer_effort is not None and (write_dcp or keep_effort):
            payload[_RENDERER_EFFORT_KEY] = renderer_effort
        else:
            payload.pop(_RENDERER_EFFORT_KEY, None)
        self._resume_state.value = dict(payload)
        self._joint_state = dict(payload)
        self._restored_consecutive_empty = None
        if not durable:
            return False

        from contextlib import contextmanager

        worker = getattr(self, "monitoring_output", None)
        monitor = getattr(worker, "monitor", None)
        worker_dir = getattr(worker, "directory", None) if monitor is None else None
        record_timing = monitor is not None or worker_dir is not None
        started_ns = time.monotonic_ns() if record_timing else None
        phases = {}
        scan_stats = {} if record_timing else None
        failed_stage = None
        error_type = None
        receipt = None

        @contextmanager
        def measure(stage):
            nonlocal failed_stage
            if not record_timing:
                yield
                return
            begin_ns = time.monotonic_ns()
            try:
                yield
            except BaseException:
                failed_stage = stage
                raise
            finally:
                end_ns = time.monotonic_ns()
                phases[stage] = {
                    "started_monotonic_ns": begin_ns,
                    "finished_monotonic_ns": end_ns,
                    "seconds": (end_ns - begin_ns) / 1_000_000_000,
                }

        def emit_checkpoint_stage(stage, *, flush=False):
            if monitor is None:
                return
            try:
                monitor.safe_emit(
                    {
                        "event": "checkpoint_stage",
                        "policy_version": policy_version,
                        "step_serial": payload["step_serial"],
                        "rank": _trainer_rank(),
                        "stage": stage,
                        "monotonic_ns": time.monotonic_ns(),
                    }
                )
                if flush:
                    flush_events = getattr(monitor, "flush", None)
                    if callable(flush_events):
                        flush_events()
            except Exception:
                # Checkpoint diagnostics must never prevent the actual save.
                pass

        try:
            if write_dcp:
                # TorchTitan checks its interval again. Its last-step path can
                # export weights only, so force a regular synchronous DCP save.
                interval = getattr(manager, "interval", None)
                override = not due and interval is not None
                if override:
                    manager.interval = 1
                try:
                    if self._muon_expert_probe is not None:
                        self._muon_expert_probe.readback("before_save", self._version, _trainer_rank())
                    import torch

                    # Both the device used for object collectives and the
                    # stream ordering the model reads are thread-local.
                    stream = torch.cuda.current_stream() if torch.cuda.is_initialized() else None

                    def save_engine():
                        with contextlib.ExitStack() as stack:
                            if stream is not None:
                                stack.enter_context(torch.cuda.device(stream.device))
                                stack.enter_context(torch.cuda.stream(stream))
                            return engine.save_checkpoint(last_step=False)

                    emit_checkpoint_stage("dcp_save_started", flush=True)
                    with measure("dcp_save"):
                        if await _checkpoint_io(save_engine) is not True:
                            raise TrainerStateError("engine did not confirm the requested checkpoint")
                finally:
                    if override:
                        manager.interval = interval
                metadata = step_dir / ".metadata"
                emit_checkpoint_stage(
                    "dcp_save_returned"
                    if metadata.is_file()
                    else "dcp_save_returned_without_metadata"
                )
            if _trainer_rank() == 0:
                if self._vocab_override:
                    from titaninfra.recipes.action.assets import copy_override, read_override

                    with measure("vocabulary_assets"):
                        if write_dcp:
                            copy_override(self._hf_ckpt_path, step_dir, self._vocab_override)
                        elif read_override(step_dir) != self._vocab_override:
                            raise TrainerStateError("checkpoint vocabulary changed on an empty step")
                if verify_files:
                    from titaninfra.rl.checkpoint_integrity import CHECKPOINT_INTEGRITY_KEY, build_checkpoint_integrity

                    if write_dcp:
                        import torch.distributed as dist

                        writers = dist.get_world_size() if dist.is_initialized() else 1
                        with measure("integrity_scan"):
                            receipt = await _checkpoint_io(
                                lambda: build_checkpoint_integrity(
                                    step_dir,
                                    expected_rank_count=writers,
                                    hash_workers=self._config.resources.checkpoint_hash_workers,
                                    prefetch_depth=getattr(self._config.resources, "checkpoint_prefetch_depth", 0),
                                    scan_stats=scan_stats,
                                )
                            )
                    else:
                        # Empty steps reuse the immutable DCP receipt and only advance the durable cursor.
                        with measure("integrity_reuse"):
                            previous = json.loads(sidecar.read_text(encoding="utf-8"))
                            if previous.get("task_pair_digest") != self._task_pair_digest:
                                raise TrainerStateError("task pair changed on an empty checkpoint refresh")
                            _check_bound_optimizer(payload, previous)
                            if previous.get("inkling2_mtp") != payload.get("inkling2_mtp"):
                                raise TrainerStateError("draft changed on an empty checkpoint refresh")
                            receipt = previous[CHECKPOINT_INTEGRITY_KEY]
                    payload[CHECKPOINT_INTEGRITY_KEY] = receipt
                with measure("sidecar_commit"):
                    _write_sidecar_atomically(sidecar, payload)
        except BaseException as error:
            error_type = type(error).__name__
            raise
        finally:
            if record_timing:
                try:
                    finished_ns = time.monotonic_ns()
                    report = {
                        "event": "checkpoint_timing",
                        "policy_version": policy_version,
                        "step_serial": payload["step_serial"],
                        "optimizer_updated": optimizer_updated,
                        "forced": force,
                        "status": "returned" if error_type is None else "failed",
                        "started_monotonic_ns": started_ns,
                        "finished_monotonic_ns": finished_ns,
                        "seconds": (finished_ns - started_ns) / 1_000_000_000,
                        "phases": phases,
                    }
                    if error_type is not None:
                        report.update(error_type=error_type, failed_stage=failed_stage)
                    if receipt is not None:
                        files = receipt["files"]
                        shards = [entry["size_bytes"] for name, entry in files.items() if name.endswith(".distcp")]
                        if scan_stats:
                            # Keep timing and process I/O out of the immutable recovery receipt.
                            for name, stats in scan_stats["shards"].items():
                                stats["size_bytes"] = files[name]["size_bytes"]
                            report["integrity_readback"] = scan_stats
                        report.update(
                            dcp_shards=len(shards),
                            integrity_workers=(
                                min(self._config.resources.checkpoint_hash_workers, len(shards))
                                if "integrity_scan" in phases else 0
                            ),
                            integrity_prefetch_depth=(
                                getattr(self._config.resources, "checkpoint_prefetch_depth", 0)
                                if "integrity_scan" in phases else 0
                            ),
                            dcp_shard_bytes=sum(shards),
                            dcp_metadata_bytes=files[".metadata"]["size_bytes"],
                        )
                    if monitor is not None:
                        monitor.safe_emit(report)
                        if error_type is not None:
                            monitor.flush()
                    else:
                        # Each worker owns its directory. Keep timings separate from
                        # checkpoint-events.jsonl, which counts engine callbacks only.
                        identity = ("task", "run_id", "attempt", "config_digest", "host", "pid", "role", "rank")
                        report.update({key: worker.state.get(key) for key in identity})
                        with (worker_dir / "checkpoint-timing.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(report, allow_nan=False) + "\n")
                except BaseException:
                    # A telemetry failure cannot change the checkpoint result or conceal the primary exception.
                    pass
        if write_dcp and check_cursor:
            self._plain_sync_durable_state = _sync_cursor_snapshot(payload)
        return True

    def _restore_joint_state(self, engine: Any) -> dict[str, Any]:
        """Joint state for a restored engine: sidecar-validated, never guessed.

        Fresh (step 0) exposes the zero state. At step N > 0 the committed
        sidecar next to the step-N checkpoint must exist (a candidate
        checkpoint is never treated as a committed barrier) and its
        ``policy_version`` must equal the mirrored value restored with the
        checkpoint — otherwise the checkpoint is internally inconsistent.
        """
        step = engine.num_completed_steps
        mirrored = self._resume_state.loaded
        sampling = _candidate_sampling(self._config)
        if isinstance(mirrored, Mapping):
            try:
                validate_stream_cursor(mirrored)
            except ValueError as exc:
                raise TrainerStateError(str(exc)) from exc
        if step == 0:
            if mirrored is not None:
                raise TrainerStateError("engine at step 0 unexpectedly restored an RL checkpoint mirror")
            state = _zero_joint_state()
            state.update(dist_muon_binding(self._config))
            if sampling is not None:
                state[_CANDIDATE_KEY] = sampling
            return state
        sidecar_path = _checkpoint_root(self._config) / f"step-{step}" / _SIDECAR_NAME
        if (sidecar_path.parent / "PRUNED_NOT_RESUMABLE.json").exists():
            raise TrainerStateError(f"checkpoint {sidecar_path.parent} was pruned and cannot be resumed")
        if not sidecar_path.is_file():
            raise TrainerStateError(
                f"engine restored {step} completed steps but no committed sidecar "
                f"exists at {sidecar_path}; refusing to treat a candidate "
                "checkpoint as a committed barrier"
            )
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TrainerStateError(
                f"committed sidecar {sidecar_path} is unreadable: {exc}"
            ) from exc
        if not isinstance(sidecar, dict):
            raise TrainerStateError(
                f"committed sidecar {sidecar_path} must hold a JSON object, got "
                f"{type(sidecar).__name__}"
            )
        try:
            _validate_joint_state_shape(sidecar)
        except ValueError as exc:
            raise TrainerStateError(str(exc)) from exc
        draft = self._mtp.receipt(step) if self._mtp is not None else None
        if (
            sidecar.get("inkling2_mtp") != draft
            or (mirrored.get("inkling2_mtp") if isinstance(mirrored, Mapping) else None) != draft
        ):
            raise TrainerStateError("restored draft, committed sidecar and policy checkpoint disagree")
        from titaninfra.recipes.action.assets import read_override

        if (
            read_override(sidecar_path.parent) != self._vocab_override
            or sidecar.get("vocab_override") != self._vocab_override
            or (isinstance(mirrored, Mapping) and mirrored.get("vocab_override") != self._vocab_override)
        ):
            raise TrainerStateError("checkpoint and trainer vocabulary overrides differ")
        mirrored_version = (
            mirrored.get("policy_version") if isinstance(mirrored, Mapping) else None
        )
        if mirrored_version != sidecar["policy_version"]:
            raise TrainerStateError(
                f"committed sidecar at {sidecar_path} says policy_version "
                f"{sidecar['policy_version']} but the restored checkpoint state "
                f"says {mirrored_version!r}; refusing an inconsistent resume"
            )
        if sampling is None:
            _check_candidate_binding(None, sidecar)
            _check_candidate_binding(None, mirrored)
        _check_training_determinism(self._config, sidecar, mirrored)
        _check_checkpoint_renderer_effort(self._config, sidecar, "committed checkpoint sidecar", allow_legacy=True)
        _check_checkpoint_renderer_effort(self._config, mirrored, "restored DCP mirror", allow_legacy=True)
        if (_RENDERER_EFFORT_KEY in sidecar) != (_RENDERER_EFFORT_KEY in mirrored):
            raise TrainerStateError("renderer_effort exists on only one of the checkpoint sidecar and DCP mirror")
        length_penalty = _checkpoint_length_penalty(self._config)
        _check_checkpoint_length_penalty(length_penalty, sidecar, "committed checkpoint sidecar")
        _check_checkpoint_length_penalty(length_penalty, mirrored, "restored DCP mirror")
        match_export_dtypes = _match_hf_export_dtypes(self._config)
        _check_checkpoint_hf_export_dtypes(match_export_dtypes, sidecar, "committed checkpoint sidecar")
        _check_checkpoint_hf_export_dtypes(match_export_dtypes, mirrored, "restored DCP mirror")
        if self._draft_binding is not None:
            self._draft_binding.validate_barrier(sidecar, len(self._generator_configs))
        elif isinstance(sidecar.get("weight_receipt"), Mapping) and "draft_export" in sidecar["weight_receipt"]:
            raise TrainerStateError("restoring online draft publication requires online serving")
        digests = (self._task_pair_digest, sidecar.get("task_pair_digest"), mirrored.get("task_pair_digest"))
        if draft is not None or any(value is not None for value in digests):
            if not (
                (digests[0] or (digests[0] is None and draft is not None))
                and digests[0] == digests[1] == digests[2]
                and mirrored_version == step
            ):
                raise TrainerStateError("task pair, committed sidecar and restored checkpoint disagree")
            try:
                _validate_joint_state_shape(mirrored)
            except ValueError as exc:
                raise TrainerStateError(f"invalid task pair checkpoint state: {exc}") from exc
            _check_publication(sidecar, mirrored, step)
            # An empty synchronous step may refresh the sidecar without writing another DCP.
            if sampling is None and not _matches_empty_draws(self._config, sidecar, mirrored):
                raise TrainerStateError("task pair cursor or totals disagree with the committed checkpoint")
        elif any(key in sidecar for key in DIST_MUON_KEYS) or any(
            sidecar.get(field) is not None for field in _PUBLICATION_FIELDS
        ):
            _check_publication(sidecar, mirrored, step)
        elif any(mirrored.get(field) is not None for field in _PUBLICATION_FIELDS):
            # Older unbound controllers erased both fields on empty refresh.
            # Allow that legacy restart only for a later draw. Never synthesize
            # a publication or assume a fixed queue length for async trainers.
            serial = mirrored.get("step_serial")
            if sampling is not None or type(serial) is not int or sidecar["step_serial"] <= serial:
                raise TrainerStateError("publication missing from the committed checkpoint sidecar")
            _check_publication(mirrored, mirrored, step)
        synchronous = isinstance(getattr(self._config, "schedule", None), SyncConfig)
        if sampling is not None or (synchronous and draft is None and all(value is None for value in digests)):
            _check_plain_sync_cursor(self._config, sidecar, mirrored, physical_step=step)
            self._plain_sync_durable_state = _sync_cursor_snapshot(mirrored)
        if synchronous or sampling is not None:
            # Only empty draws can advance this validated sidecar past the
            # physical save. Earlier gaps ended at a successful update.
            gap = sidecar["step_serial"] - mirrored["step_serial"]
            self._restored_consecutive_empty = gap if gap or sampling is not None else None
        return sidecar

    async def resume_state(self) -> dict[str, Any]:
        """The joint committed-barrier state (restored, or updated by saves)."""
        self._ensure_initialized()
        state = dict(self._joint_state)
        if _CANDIDATE_KEY in state:
            state[_CANDIDATE_KEY] = dict(state[_CANDIDATE_KEY])
            state["totals"] = dict(state["totals"])
        if self._restored_consecutive_empty is not None:
            state["consecutive_empty"] = self._restored_consecutive_empty
        if _LENGTH_PENALTY_KEY in state:
            state[_LENGTH_PENALTY_KEY] = dict(state[_LENGTH_PENALTY_KEY])
        if _RENDERER_EFFORT_KEY in state:
            state[_RENDERER_EFFORT_KEY] = dict(state[_RENDERER_EFFORT_KEY])
        return state

    async def release_unused_memory(self) -> Mapping[str, int | float]:
        """Release this rank's unused CUDA allocator cache and report counters.

        Co-located schedule (train -> release -> vLLM wake): after the
        optimizer step has materialized AdamW state, the trainer's caching
        allocator still holds reserved-but-unused blocks that the woken vLLM
        server cannot reclaim, so the next rollout generation OOMs. This
        releases exactly those blocks on every trainer rank — model, master
        weights and optimizer state stay resident; completed gradients are dropped,
        and ``empty_cache`` cannot lower the live-tensor floor — and returns
        this rank's real byte counters read around the release. Requires
        ``initialize()``; raises :class:`TrainerStateError` after ``close()`.
        """
        self._ensure_initialized()
        self._require_no_open_stream()
        if self._config.resources.is_colocated:
            for part in _require_engine(self._engine).model_parts:
                part.zero_grad(set_to_none=True)
        stats = await asyncio.to_thread(_release_unused_cuda_memory)
        logger.info(
            "RL trainer released unused CUDA memory: allocated %d -> %d bytes, "
            "reserved %d -> %d bytes (released_reserved=%d)",
            stats["allocated_before"],
            stats["allocated_after"],
            stats["reserved_before"],
            stats["reserved_after"],
            stats["released_reserved"],
        )
        return stats

    # -- weight publish ------------------------------------------------------

    def _check_publish_state(self, version: int) -> None:
        """Check the joint commit even when the generator receives only target weights."""
        draft = self._mtp
        receipt = None
        error = None
        try:
            if version != self._version:
                raise StaleVersionError(
                    f"publish version={version} but the committed policy version is "
                    f"{self._version}; refusing to publish weights that were never trained"
                )
            if self._publish_incomplete:
                raise TrainerStateError("Incomplete native weight publish; restore a verified barrier before retry")
            if draft is None:
                return
            if self._engine is None or self._engine.num_completed_steps != version:
                raise TrainerStateError(f"engine step does not match draft publication version {version}")
            receipt = draft.receipt(version)
            if self._draft_binding is not None and receipt["recipe_sha256"] != self._draft_binding.recipe_sha256:
                raise TrainerStateError("online draft recipe differs from the controller")
        except Exception as exc:
            if draft is None:
                raise
            error = exc
        # A failed commit may have advanced only some ranks. Include local
        # errors so peers cannot start sending or hang waiting for this rank.
        self._agree_trainer_receipt((version, receipt), error, stage="draft publication")

    async def publish_weights(self, version: int) -> WeightPublishReceipt:
        """Gather once for one or more native dense vLLM NCCL channels.

        Incompatible custom engines retain their own per-channel send calls.
        All trainer ranks participate in either path.
        """
        from titaninfra.rl.weights.nccl_fanout import can_fanout, send_weights_fanout

        self._ensure_initialized()
        self._require_no_open_stream()
        self._check_publish_state(version)
        from contextlib import nullcontext

        from titaninfra.config._rl_numerics import resolve_renderer_family
        from titaninfra.rl.weights.channel_plan import channel_agreement, preflight_channels, read_channel_workers

        # Engine-only restore probes can read legacy recipes. Publication needs a real renderer.
        resolve_renderer_family(self._config)
        native = self._transfer_factory is _default_transfer_factory and self._config.weights.backend == "nccl"
        channel_workers = ()

        async def read_workers(previous=()):
            return await read_channel_workers(
                self._channel_plans,
                [client._inner for client in self._transfer_clients],
                disjoint=not self._config.resources.is_colocated,
                previous=previous,
            )

        # Clear only after a complete receipt. A failed attempt may have changed
        # a subset of workers, even when the last finish RPC did not return.
        if self._muon_expert_probe is not None:
            self._muon_expert_probe.readback("before_publish", version, _trainer_rank())
        self._publish_incomplete = native
        timings = {"build_source_s": 0.0}
        if not self._transfer_engines:
            build_start = time.perf_counter()
            phase_start = build_start

            def finish_setup_phase(name: str) -> None:
                # Partition the legacy build_source_s interval on this rank.
                # Charge each collective wait once, to the phase it closes.
                nonlocal phase_start
                now = time.perf_counter()
                timings[f"setup/{name}_s"] = now - phase_start
                phase_start = now

            self._transfer_rank = _trainer_rank()
            plans = ()
            if native:
                build_error = None
                workers = 0
                try:
                    workers = int(os.environ.get("TITANINFRA_RL_NCCL_INFERENCE_WORKERS", "1"))
                    self._transfer_source = self._build_weight_source()
                except Exception as exc:
                    build_error = exc
                output = getattr(self, "monitoring_output", None)
                directory = getattr(output, "directory", None)
                finish_setup_phase("source")
                plans = preflight_channels(
                    self._transfer_source,
                    rank=self._transfer_rank,
                    replicas=tuple(g.base_url for g in self._generator_configs),
                    base_port=self._config.weights.nccl_base_port,
                    workers=workers,
                    build_error=build_error,
                    evidence_path=None if directory is None else Path(directory) / "weight-transfer-plan.json",
                    policy_version=version,
                )
                self._channel_plans = plans
                finish_setup_phase("plan")
            else:
                self._transfer_source = self._build_weight_source()
                finish_setup_phase("source")
            with channel_agreement("worker inventory") if native else nullcontext():
                for generator_config in self._generator_configs:
                    client = self._weight_client_factory(generator_config)
                    self._transfer_clients.append(client)
                if native and self._transfer_rank == 0:
                    initial_workers = await read_workers()
            finish_setup_phase("inventory")
            journal = None
            if native and self._plan.diagnostics.resources.training_memory:
                journal = getattr(getattr(self, "monitoring_output", None), "monitor", None)
            if journal is not None:
                from titaninfra.monitoring.memory import observe_weight_channel_init_memory

            with channel_agreement("rendezvous") if native else nullcontext():
                for index, generator_config in enumerate(self._generator_configs):
                    client = self._transfer_clients[index]
                    memory = (
                        observe_weight_channel_init_memory(
                            journal,
                            policy_version=version,
                            replica_index=index,
                            trainer_rank=self._transfer_rank,
                            channel_rank=plans[index].trainers.index(self._transfer_rank),
                            channel_world_size=plans[index].world_size,
                            master_port=plans[index].port,
                        )
                        if journal is not None and self._transfer_rank in plans[index].trainers
                        else nullcontext()
                    )
                    with memory as record_engine:
                        engine = self._transfer_factory(
                            backend=self._config.weights.backend,
                            rank=self._transfer_rank,
                            client=client,
                            source=self._transfer_source,
                            generator_config=generator_config,
                            master_port=self._config.weights.nccl_base_port + index,
                            **({"channel_plan": plans[index]} if native else {}),
                        )
                        if record_engine is not None:
                            record_engine(engine)
                    self._transfer_engines.append(engine)
                    if native:
                        plans[index].check_engine(engine, self._transfer_rank)
                finish_setup_phase("rendezvous")
                if native and self._transfer_rank == 0:
                    self._channel_workers = await read_workers(initial_workers)
                if native and len(plans) > 1 and not can_fanout(self._transfer_engines):
                    raise ValueError("Incompatible native NCCL channels cannot share the trainer gather")
            finish_setup_phase("ready")
            timings["build_source_s"] = phase_start - build_start
        # Stage the server-side label for this round (consumed by the adapter's
        # no-arg finish); the receipt below only exists after send_weights
        # returns without raising, so a failed round never reports a version.
        start = time.perf_counter()
        transaction = getattr(self._transfer_source, "publish_transaction", nullcontext)
        with transaction(), channel_agreement("publish") if native else nullcontext():
            dense_fanout = self._config.weights.backend != "sparse_nccl" and (
                native or can_fanout(self._transfer_engines)
            )
            if self._config.weights.backend == "sparse_nccl":
                await asyncio.to_thread(self._publish_sparse, version, timings)
            elif dense_fanout:
                import torch

                for client in self._transfer_clients:
                    self._stage_pending_weight_version(str(version), client)
                fanout_start = time.perf_counter()
                # The current CUDA device is thread-local. NCCL object
                # collectives on a pool thread must use this trainer's device.
                device = torch.cuda.current_device() if native and torch.cuda.is_available() else None

                def send_dense():
                    with torch.cuda.device(device) if device is not None else nullcontext():
                        send_weights_fanout(self._transfer_engines, self._transfer_source)

                await asyncio.to_thread(send_dense)
                key = "fanout_s" if len(self._transfer_engines) > 1 else "per_channel_s.0"
                timings[key] = time.perf_counter() - fanout_start
            else:
                channels = zip(self._transfer_clients, self._transfer_engines, strict=True)
                for index, (client, engine) in enumerate(channels):
                    self._stage_pending_weight_version(str(version), client)
                    channel_start = time.perf_counter()
                    await asyncio.to_thread(engine.send_weights)
                    timings[f"per_channel_s.{index}"] = time.perf_counter() - channel_start
            if native and self._transfer_rank == 0:
                if not dense_fanout:
                    # Sparse publication does not use send_weights_fanout, so
                    # retain its existing per-replica version acknowledgement.
                    for index, client in enumerate(self._transfer_clients):
                        actual = await client._inner.current_version()
                        if actual != str(version):
                            raise RuntimeError(
                                f"Replica {index} has stale version {actual!r}, expected {version}"
                            )
                        logger.info("Weight replica=%d acknowledged version=%s", index, actual)
                readback_start = time.perf_counter()
                channel_workers = await read_workers(self._channel_workers)
                timings["worker_readback_s"] = time.perf_counter() - readback_start
                output = getattr(self, "monitoring_output", None)
                if output is not None:
                    output.state["weight_publish"] = {
                        "policy_version": version,
                        "channel_workers": list(channel_workers),
                    }
                    output.persist()
        timings["send_weights_s"] = time.perf_counter() - start
        ulp_metrics = None
        if self._plan.enabled:
            consume_start = time.perf_counter()
            consume_ulp_metrics = getattr(self._transfer_source, "consume_last_ulp_metrics", None)
            ulp_metrics = consume_ulp_metrics() if callable(consume_ulp_metrics) else None
            timings["ulp_consume_s"] = time.perf_counter() - consume_start
        receipt = WeightPublishReceipt(
            policy_version=version,
            weight_version=str(version),
            backend=self._config.weights.backend,
            num_parameters=len(self._transfer_source.metadata),
            sender_rank=self._transfer_rank if self._transfer_rank is not None else 0,
            timings=timings,
            num_generators=len(self._generator_configs),
            ulp_metrics=ulp_metrics,
            channel_workers=channel_workers,
        )
        if self._draft_binding is not None and receipt.sender_rank == 0:
            start = time.perf_counter()
            exported = await asyncio.to_thread(self._draft_binding.export, self._mtp, version)
            timings["draft_export_s"] = time.perf_counter() - start
            receipt = DraftPublishReceipt(**dataclasses.asdict(receipt), draft_export=exported)
        if self._muon_expert_probe is not None:
            self._muon_expert_probe.readback("after_publish", version, _trainer_rank())
        if self._plan.enabled and (output := getattr(self, "monitoring_output", None)) is not None:
            # Read only after publish_transaction exits. This rank can report
            # its completed source pass, independently of receiver checksums.
            dtypes = getattr(self._transfer_source, "observed_transfer_dtypes", None)
            output.state.setdefault("trainer_numerics", {})["export"] = {
                "policy_version": version,
                "owner_dtypes": sorted(str(d).removeprefix("torch.") for d in dtypes) if dtypes else None,
            }
        self._publish_incomplete = False
        return receipt

    def _publish_sparse(self, version, timings):
        from contextlib import closing

        from titaninfra.rl.weights.nccl_fanout import can_sparse_fanout, send_sparse_chunk_fanout

        source = self._transfer_source
        seed = not source.seeded
        start = time.perf_counter()
        sent = 0.0
        with source.collective_step():
            if source.rank == 0:
                for client in self._transfer_clients:
                    self._stage_pending_weight_version(str(version), client)
                    client.start_weight_update()
        sent += time.perf_counter() - start
        with closing(source.prime() if seed else source.diff()) as chunks:
            for patches in chunks:
                before = time.perf_counter()
                with source.collective_step():
                    if source.rank == 0:
                        if can_sparse_fanout(self._transfer_engines):
                            send_sparse_chunk_fanout(self._transfer_engines, patches)
                        else:
                            for engine in self._transfer_engines:
                                engine.send_weight_chunk(patches)
                sent += time.perf_counter() - before
        before = time.perf_counter()
        with source.collective_step():
            if source.rank == 0:
                for client in self._transfer_clients:
                    client.finish_weight_update()
        sent += time.perf_counter() - before
        timings.update(seed=int(seed), sparse_send_s=sent,
                       diff_and_gather_s=time.perf_counter() - start - sent)
        timings.update(source.consume_last_delta_metrics())

    def _build_weight_source(self) -> Any:
        import torch

        from titaninfra.rl.services.actor_critic.engine import (
            VALUE_HEAD_STATE_DICT_PREFIX,
        )

        source_cls, export_scope_cls = _hf_source_classes()
        engine = _require_engine(self._engine)
        state_dict = {
            name: tensor
            for model_part in engine.model_parts
            for name, tensor in model_part.state_dict().items()
            if not name.startswith(VALUE_HEAD_STATE_DICT_PREFIX)
        }
        adapter = engine.state_dict_adapter
        if self._text_export is not None:
            scope, expected = self._text_export
        elif self._config.model.family in ("deepseek_v3", "deepseek_v4", "qwen3_5"):
            from titaninfra.rl.weights.policy import policy_export

            mtp = getattr(self._config, "mtp", None)
            state_dict, adapter, scope, expected = policy_export(
                self._config.model.family, state_dict, adapter,
                _expected_hf_keys(self._hf_ckpt_path), self._hf_ckpt_path,
                expected_enabled=mtp is not None and not mtp.detached,
            )
        else:
            trainable, frozen = _export_prefixes(self._config.model.family)
            expected = _expected_hf_keys(self._hf_ckpt_path)
            if self._config.model.family == "inkling2_loop":
                from titaninfra.rl.weights.inkling import ServingAdapter, serving_names

                expected = {name for key in expected for name in serving_names(key)}
                trainable = ("model.llm.",)
                adapter = ServingAdapter(adapter)
            scope = export_scope_cls(
                trainable_prefixes=trainable,
                frozen_prefixes=frozen,
                revision=self._hf_ckpt_path,
            )
        options = {}
        if self._config.weights.backend == "sparse_nccl":
            from vllm.distributed.weight_transfer.sparse_nccl_engine import SparseWeightPatch

            from titaninfra.rl.weights.sparse_delta import SparseDeltaWeightSource

            source_cls = SparseDeltaWeightSource
            options["patch_type"] = SparseWeightPatch
            options["sparse_cpu_offload"] = self._config.weights.sparse_cpu_offload
        transfer_dtype = getattr(torch, self._config.weights.transfer_dtype)
        if getattr(self._config.weights, "match_inkling2_hf_export_dtypes", False):
            from titaninfra.rl.weights.hf_source import hf_export_input_dtypes

            if (self._config.model.family, self._config.weights.backend, transfer_dtype) != (
                "inkling2_loop",
                "nccl",
                torch.bfloat16,
            ):
                raise ValueError("matching cold HF export dtypes requires Inkling2 BF16 dense NCCL publication")
            options["export_input_dtypes"] = hf_export_input_dtypes(state_dict, engine.model_parts, transfer_dtype)
        source = source_cls(
            **options,
            state_dict=state_dict,
            adapter=adapter,
            transfer_dtype=transfer_dtype,
            scope=scope,
            expected_hf_keys=expected,
            ulp_sample_size=self._plan.rl.weight_ulp_sample_size,
            collect_ulp_metrics=self._plan.enabled,
        )
        logger.info(
            "RL weight source: %d exported / %d frozen / %d missing / %d unexpected",
            len(source.completeness().exported),
            len(source.completeness().frozen),
            len(source.completeness().missing),
            len(source.completeness().unexpected),
        )
        return source

    # -- internals -----------------------------------------------------------

    def _default_group_bridge(self, group: RolloutGroup, algorithm: Any) -> Any:
        """Real Task 2 bridge with a service-allocated stable group index."""
        return _build_training_sample_group(
            group, algorithm, self._group_index_for(group.group_id),
            collect_block_ids=self._plan.rl.block_metrics,
            record_response_origins=(
                self._logprob_observer is not None and self._plan.rl.parity.mode != "off"
            ),
        )

    def _stage_pending_weight_version(self, weight_version: str, client: Any) -> None:
        """Hand the server-side label to the weight-sync client for this round.

        vLLM 0.33.1's NCCL engine ends the round with a bare
        ``finish_weight_update()``; clients exposing ``pending_weight_version``
        (the titaninfra adapter) forward the staged label there and consume it.
        Custom clients without the seam drive their own labeling.
        """
        if hasattr(client, "pending_weight_version"):
            client.pending_weight_version = weight_version

    def _group_index_for(self, group_id: Any) -> int:
        """Stable, monotonically allocated integer for one controller group_id.

        First-sight allocation (never a hash): the controller generates unique
        group ids per run, and the same id always maps to the same upstream
        ``RolloutTurnID.group_id`` so training records stay routeable.
        """
        key = str(group_id)
        index = self._group_indices.get(key)
        if index is None:
            index = self._next_group_index
            self._group_indices[key] = index
            self._next_group_index += 1
        return index

    def _ensure_initialized(self) -> None:
        if self._closed:
            raise TrainerStateError("trainer service is closed")
        if not self._initialized:
            raise TrainerStateError("trainer service is not initialized")
