"""Contract tests for ``titaninfra.rl.services.trainer.RLTrainerService`` (plan 2026-11-28-rl-sync-p2.md Task 5).

The production module has since landed; this file remains the executable
contract pinning its behavior.

Expected public surface (``titaninfra.rl.services.trainer``):

* ``RLTrainerService(config: RLConfig, hf_ckpt_path: str, *, engine_factory=None,
  batcher_factory=None, weight_client_factory=None, transfer_factory=None,
  group_bridge=None)``. The five factories are keyword-only test seams; their
  defaults are the real builders and must lazily import torch/torchtitan/vLLM
  inside the function body so this module imports on a CPU-only host.
* ``TrainerStateError(RuntimeError)`` — lifecycle violations (use before
  ``initialize``, double ``initialize``, use after ``close``).
* ``StaleVersionError(RuntimeError)`` — ``expected_version`` / publish version
  does not equal the engine's completed-step count.
* ``WeightPublishReceipt`` — frozen record returned by ``publish_weights``:
  ``policy_version``, ``weight_version`` (``str(policy_version)``), ``backend``,
  ``num_parameters``, ``sender_rank``, ``timings`` (contains
  ``"send_weights_s"``).
* ``VLLMWeightSyncClientAdapter`` — bridges the official synchronous vLLM
  ``VLLMWeightSyncClient`` protocol names onto the existing (async, shorter
  names) titaninfra ``VLLMWeightClient``; an awaitable inner call runs on a
  private loop, which is only legal outside a running event loop (the service
  drives ``send_weights`` through ``asyncio.to_thread``), so cross-event-loop
  misuse is a loud error, never silent.

Service contract pinned here:

* async ``initialize()`` drives the real upstream call points in order:
  ``engine_factory(config, hf_ckpt_path)`` (constructs the uninitialized
  ``TrainingEngine`` on the pretrain spec path — model spec /
  FSDP/EP/QK-Clip preserved), then ``engine.initialize(hf_assets_path=...,
  extra_states={"resume": <stateful>})``, then ``engine.load_checkpoint()``;
  the upstream ``Batcher`` is built in-process with ``rdma_min_tensor_bytes=
  None`` via plain-data kwargs (the upstream ``Batcher.Config`` construction
  stays inside the lazy default factory) and the loss is the upstream
  ``GRPOLoss`` with the recipe's ``clip_epsilon`` (token-mean denominator is
  inherent to upstream GRPOLoss; the recipe already forces
  ``loss_reduction="token_mean"``). When ``algorithm.expert_replay.enabled``
  the kwargs carry the frozen ``ExpertReplayConfig`` spec and the same
  ``.build(...)`` path selects the ``ExpertReplayBatcher`` subclass (a partial
  batch rebuilds from the same kwargs, so the selection carries over); when
  disabled the kwargs and the built class are exactly the legacy ones. The
  RolloutGroup -> upstream
  TrainingSampleGroup conversion is delegated per group to ``group_bridge``;
  the default bridge is real: ``group_advantages`` under the current
  GRPOConfig, then ``rollout_to_training_sample`` per rollout with a
  service-allocated stable ``group_index`` (first-sight per ``group_id``,
  never a hash) and the sibling ``rollout_index``.
* async ``train(groups, expected_version) -> int``: exactly one optimizer step
  per call — one packed batch (all groups through the batcher), one
  ``engine.forward_backward``, one ``engine.optim_step``; returns
  ``engine.num_completed_steps``. train() never checkpoints: the
  committed-barrier save is the owner's separate ``save_checkpoint`` call
  after the controller transaction completes. The packed grid is
  ``[group][microbatch][dp_rank]`` and the engine is a per-rank 2D consumer:
  the service slices ``row[dp_rank]`` (local rank from the engine's dp mesh,
  0 when dp is disabled) and preprocesses only the selected leaves. The
  version advances only when the optimizer step committed; any failure
  propagates with the version unchanged and the oldest batch released in a
  ``finally``. ``train`` is a thin compatibility wrapper over
  ``train_with_metrics`` and returns ``result.policy_version``.
* async ``train_with_metrics(groups, expected_version) -> TrainStepResult``:
  the same single committed optimizer step, returning a frozen
  ``TrainStepResult(policy_version, metrics)`` whose ``metrics`` manifest is
  JSON-safe by construction. Sources, extracted without ever repeating a
  forward/optimizer pass: the step loss and the per-microbatch upstream loss
  metrics (``ForwardBackwardResult.loss`` / ``loss_metrics``; every original
  scalar key preserved verbatim, combined with the upstream
  ``combine_microbatch_metrics`` rules — /max keys max, /mean/frac keys sum
  their pre-normalized shares, unknown keys keep per-microbatch values under
  ``per_microbatch_keys``);
  the grad norm returned by ``engine.optim_step()``; the LRs this step
  actually used, read from ``engine.optim.lr_schedulers.get_metrics()``
  BEFORE the scheduler advances inside the optimizer step; and the batch's
  safely-readable statistics (group/token counts and its ``metrics`` list).
  Signals the engine/batcher cannot serve carry no fabricated keys; scalar
  tensors become python numbers, and any non-finite value becomes JSON null
  plus an explicit entry in the manifest's ``nonfinite_keys`` list — never a
  silent 0. Everything that can fail is extracted before the optimizer
  commits, so a metric-extraction failure leaves the transaction state
  knowable (the version simply does not advance); a failure after the commit
  (only the grad-norm conversion) raises with the committed version named.
* async ``publish_weights(version) -> WeightPublishReceipt``: one official
  transfer engine built once (``WeightTransferTrainerFactory.trainer_init``
  equivalent: ``transfer_factory(*, backend, rank, client, source,
  generator_config)``) and one ``send_weights()`` per publish — the HTTP
  metadata and the NCCL transfer are a single transaction inside the service,
  never split across controller
  calls. vLLM 0.33.1 contract (docs.vllm.ai "Base Classes and Custom Engines",
  verified 2026-11-28): both ``trainer_init`` and ``send_weights`` run on
  **every** trainer rank; rank 0 is the sender; full-resync backends fix the
  ``WeightSource`` at ``trainer_init`` and replay it via no-argument
  ``send_weights()``. The service must therefore never gate publish on
  ``rank == 0`` itself.
* async ``save_checkpoint(state, *, optimizer_updated=True)`` /
  ``resume_state()`` / ``close()``; ``close`` is idempotent, shuts the
  transfer engine down once, and never destroys the process group (Monarch
  ``ProcMesh.stop`` owns PG teardown). ``save_checkpoint`` mirrors the joint
  state before the engine save; rank 0 then atomically writes
  ``step-N/rl_state.json`` beside the step checkpoint (non-zero ranks join
  the engine save but write no sidecar); a vacuous step updates only the
  mirrored state and sidecar, and at step 0 only the in-memory state.
  ``resume_state()`` returns the joint committed-barrier state: a restored
  step N > 0 requires the sidecar and agreement with the mirrored restored
  version, else ``TrainerStateError``; fresh runs expose the zero state.
* async ``release_unused_memory() -> Mapping[str, int | float]``: releases
  the trainer rank's unused CUDA allocator cache (``torch.cuda.empty_cache``)
  in the co-located window between the train phase and the vLLM wake, and
  returns this rank's real counters read around the release:
  ``allocated_before`` / ``reserved_before`` / ``allocated_after`` /
  ``reserved_after`` / ``released_reserved`` (bytes). The release never
  moves or deletes model/master/optimizer/grad state — ``empty_cache`` only
  returns reserved-but-unused blocks, so it cannot lower the live-tensor
  floor; a CUDA-less host truthfully reports zeros. Requires
  ``initialize()`` and fails loudly after ``close()``.

Scope limits (deliberate):

* Fake engine/batcher/transfer/client factories record calls only; no Monarch,
  no vLLM, no torchstore, no external RL framework, no root
  ``Trainer.train``/dataloader. These
  CPU fakes prove orchestration and version discipline, never real Kimi
  weights — that evidence is reserved for the skipped remote case at the
  bottom (GPU dev node, 2 trainer ranks EP=2+FSDP, native vLLM 0.35.0).

Naming facts pinned for the implementer:

* Controller seam (``tests/rl/test_sync_controller.py``): ``train(groups,
  expected_version) -> int`` and ``publish_weights(version) -> receipt`` — this
  service matches it verbatim.
* Monarch actor test (``tests/rl/test_monarch_actors.py``, Task 4) currently
  pins ``TrainerActor`` endpoints ``get_policy_version`` / ``optim_step`` /
  ``close`` against a fake service with those names; that fake predates the
  Task 3 seam and must be renamed (to ``train`` / ``publish_weights`` /
  ``save_checkpoint`` / ``resume_state`` / ``close``) when this service lands.
* titaninfra ``VLLMWeightClient`` (``titaninfra/rl/backends/vllm/weights.py``)
  names differ from the official ``VLLMWeightSyncClient`` protocol
  (``init_transfer_engine`` vs ``init_weight_transfer_engine``,
  ``start_update`` vs ``start_weight_update``, ``finish_update`` vs
  ``finish_weight_update``); ``VLLMWeightSyncClientAdapter`` bridges them.
* Upstream torchtitan RL ``Trainer`` names (``forward_backward`` /
  ``optim_step`` / ``get_resume_state``) are internal here; the public service
  names are ``train`` / ``publish_weights`` / ``resume_state``.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import importlib.util
import json
import logging
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import (
    DisjointGPUConfig,
    ExpertReplayConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    GRPOConfig,
    PPOConfig,
    RLConfig,
    RLGeneratorConfig,
    RolloutConfig,
    StabilityConfig,
    SyncConfig,
    VLLMWeightConfig,
)
from titaninfra.rl.services.trainer import (
    RLTrainerService,
    StaleVersionError,
    TrainerStateError,
    TrainStepResult,
    VLLMWeightSyncClientAdapter,
    WeightPublishReceipt,
)
from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    TokenProvenance,
    Turn,
)
from titaninfra.rl.weights.hf_source import KimiHFWeightSource

_GROUP_SIZE = 2
_NUM_PROMPTS = 2

_DATASET_PATH = "titaninfra.config:ArithmeticDatasetConfig"
_ROLLOUT_FN_PATH = "examples.rl.math_env:rollout"
_REWARD_FN_PATH = "examples.rl.math_env:reward"


# ---------------------------------------------------------------------------
# Recipe / domain fixtures
# ---------------------------------------------------------------------------


def _model(**overrides):
    kwargs = {"name": "kimi_k2_7/Kimi-VL-A3B"}
    kwargs.update(overrides)
    return make_test_model_config(**kwargs)


def _train(**overrides):
    kwargs = dict(
        steps=2,
        global_batch_size=_GROUP_SIZE * _NUM_PROMPTS,
        seq_len=2048,
        # The real Kimi text-first recipe must freeze the vision tower and the
        # multimodal projector (train-side FQNs; add vision_encoder where the
        # flavor uses it).
        freeze_params=("vision_tower", "projector"),
        ckpt_interval=1,
    )
    kwargs.update(overrides)
    return make_test_train_config(**kwargs)


def _algorithm(**overrides):
    kwargs = dict(
        group_size=_GROUP_SIZE,
        num_prompts_per_step=_NUM_PROMPTS,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
        # The ordinary fake batches have no captured expert-route artifacts.
        expert_replay=ExpertReplayConfig(enabled=False),
    )
    kwargs.update(overrides)
    return GRPOConfig(**kwargs)


def _ppo_algorithm(**overrides):
    kwargs = dict(
        group_size=_GROUP_SIZE,
        num_prompts_per_step=_NUM_PROMPTS,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
        # The ordinary fake batches have no captured expert-route artifacts.
        expert_replay=ExpertReplayConfig(enabled=False),
    )
    kwargs.update(overrides)
    return PPOConfig(**kwargs)


def _config(**overrides):
    kwargs = dict(
        model=_model(),
        train=_train(),
        algorithm=_algorithm(),
        environment=FunctionEnvConfig(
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
        resources=DisjointGPUConfig(
            trainer_gpus=2,
            generator_gpus=1,
            rollout_workers=1,
            max_concurrent_rollouts=8,
        ),
        generator=RLGeneratorConfig(
            base_url="http://127.0.0.1:18090",
            stop_token_ids=(163586,),
            policy_version=0,
            expected_weight_version="default",
            seed=42,
        ),
        weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
        schedule=SyncConfig(),
        stability=StabilityConfig(mode="strict_native", max_abs_logprob_diff=0.1, max_k3_kl=0.01),
    )
    kwargs.update(overrides)
    return RLConfig(**kwargs)


def _completion(
    request_id: str,
    policy_version: int,
    provenance: TokenProvenance | None = None,
) -> Completion:
    return Completion(
        token_ids=(91, 17),
        behavior_logprobs=(-0.2, -0.3),
        finish_reason="stop",
        policy_version=policy_version,
        request_id=request_id,
        message={"role": "assistant", "content": "ok"},
        provenance=provenance,
    )


def _group(group_id: str, rewards=(1.0, 0.0), policy_version: int = 0) -> RolloutGroup:
    return RolloutGroup(
        group_id=group_id,
        sample_id="s1",
        rollouts=tuple(
            Rollout(
                sample_id="s1",
                policy_version=policy_version,
                status=RolloutStatus.COMPLETED,
                turns=(Turn(completion=_completion(f"{group_id}-{i}", policy_version)),),
                reward=RubricOutput(reward=reward),
            )
            for i, reward in enumerate(rewards)
        ),
    )


def _trainable_group(group_id: str, rewards=(1.0, 0.0), policy_version: int = 0) -> RolloutGroup:
    """A group that satisfies the real Task 2 bridge (prompt ids + BEHAVIOR)."""
    return RolloutGroup(
        group_id=group_id,
        sample_id="s1",
        rollouts=tuple(
            Rollout(
                sample_id="s1",
                policy_version=policy_version,
                status=RolloutStatus.COMPLETED,
                turns=(
                    Turn(
                        completion=_completion(
                            f"{group_id}-{i}",
                            policy_version,
                            provenance=TokenProvenance.BEHAVIOR,
                        ),
                        prompt_token_ids=(10, 11),
                    ),
                ),
                reward=RubricOutput(reward=reward),
            )
            for i, reward in enumerate(rewards)
        ),
    )


def _multi_turn_trainable_group(
    group_id: str, rewards=(1.0, 0.0), policy_version: int = 0
) -> RolloutGroup:
    """A group satisfying the continuous multi-turn bridge: turn 0 is the
    initial prompt (10,11) + completion (91,17); turn 1 is the EXTEND env
    prompt (10,11,91,17,30) with prefix_len=4 plus completion (92,18)."""
    return RolloutGroup(
        group_id=group_id,
        sample_id="s1",
        rollouts=tuple(
            Rollout(
                sample_id="s1",
                policy_version=policy_version,
                status=RolloutStatus.COMPLETED,
                turns=(
                    Turn(
                        completion=_completion(
                            f"{group_id}-{i}",
                            policy_version,
                            provenance=TokenProvenance.BEHAVIOR,
                        ),
                        prompt_token_ids=(10, 11),
                    ),
                    Turn(
                        completion=Completion(
                            token_ids=(92, 18),
                            behavior_logprobs=(-0.4, -0.5),
                            finish_reason="stop",
                            policy_version=policy_version,
                            request_id=f"{group_id}-{i}-t1",
                            message={"role": "assistant", "content": "final"},
                            provenance=TokenProvenance.BEHAVIOR,
                        ),
                        prompt_token_ids=(10, 11, 91, 17, 30),
                        prompt_prefix_len=4,
                        bridge_action="extend",
                    ),
                ),
                reward=RubricOutput(reward=reward),
            )
            for i, reward in enumerate(rewards)
        ),
    )


def _groups(*group_ids: str) -> list[RolloutGroup]:
    return [_group(group_id) for group_id in group_ids]


# ---------------------------------------------------------------------------
# Fakes: record calls, return canned values verbatim, raise canned exceptions
# ---------------------------------------------------------------------------


def _run(coro):
    """Run one coroutine in a fresh loop with a hang guard (repo convention)."""

    async def guarded():
        return await asyncio.wait_for(coro, timeout=10)

    return asyncio.run(guarded())


class _FakeParam:
    """Minimal parameter stand-in with the requires_grad surface the freeze uses."""

    def __init__(self, requires_grad: bool):
        self.requires_grad = requires_grad

    def requires_grad_(self, value: bool = True):
        self.requires_grad = value
        return self


class _FakeModelPart:
    """One fake model shard: state_dict feeds the weight source;
    named_parameters (with requires_grad flags) feeds the freeze checks."""

    def __init__(self, tensors, named_parameters=None):
        self._tensors = dict(tensors)
        self._named = {
            fqn: _FakeParam(requires_grad)
            for fqn, requires_grad in (
                named_parameters
                if named_parameters is not None
                else {
                    "vision_tower.blocks.0.weight": True,
                    "projector.mlp.weight": True,
                    "layers.0.attn.weight": True,
                }
            ).items()
        }

    def state_dict(self):
        return dict(self._tensors)

    def named_parameters(self):
        yield from self._named.items()


class _FakeMesh:
    def __init__(self, size: int, local_rank: int):
        self._size = size
        self._local_rank = local_rank

    def size(self) -> int:
        return self._size

    def get_local_rank(self) -> int:
        return self._local_rank


class _FakeParallelismContext:
    """Exposes the dp mesh surface the service reads (degree + local rank)."""

    def __init__(self, *, dp_size: int = 1, dp_rank: int = 0, dp_enabled: bool = True, pp: int = 1):
        self.dp_size = dp_size
        self.dp_rank = dp_rank
        self.dp_enabled = dp_enabled
        self.pp = pp
        self._dp_mesh = _FakeMesh(dp_size, dp_rank) if dp_enabled else None

    def get_optional_mesh(self, name: str):
        if name == "dp":
            return self._dp_mesh
        return None


class _FakeLRSchedulers:
    """Records get_metrics calls; the values are the LRs one optimizer step will use.

    ``optim_steps_so_far`` (optional) snapshots the engine's completed-step
    count at each read so tests can pin "lr was read BEFORE the scheduler
    advanced inside optim_step".
    """

    def __init__(self, values: dict, optim_steps_so_far=None):
        self._values = dict(values)
        self._optim_steps_so_far = optim_steps_so_far
        self.calls: list[int] = []

    def get_metrics(self) -> dict:
        self.calls.append(
            self._optim_steps_so_far() if self._optim_steps_so_far is not None else -1
        )
        return dict(self._values)


class _FakeEngine:
    """Records the upstream TrainingEngine call surface the service drives.

    The optional metric knobs mirror the real upstream returns: forward_backward
    yields a ForwardBackwardResult-shaped namespace (loss tensor + per-microbatch
    loss_metrics), optim_step returns the grad-norm tensor, and
    ``optim.lr_schedulers.get_metrics()`` exposes the LRs the step will use.
    """

    def __init__(
        self,
        *,
        num_completed_steps: int = 0,
        dp_size: int = 1,
        dp_rank: int = 0,
        named_parameters: dict | None = None,
        ckpt_root: str | None = None,
        restored_resume: dict | None = None,
        loss=None,
        loss_metrics=None,
        grad_norm=None,
        lr_schedulers=None,
        loss_fn=None,
        pp: int = 1,
    ):
        self.num_completed_steps = num_completed_steps
        self.parallelism_context = _FakeParallelismContext(dp_size=dp_size, dp_rank=dp_rank, pp=pp)
        self.loss_fn = loss_fn
        self.loss_fn_calls = 0
        # Snapshot of the wrapped loss observer's drain count at each
        # optim_step entry, so tests can pin "drain happened BEFORE the
        # optimizer committed". None when no observer-shaped loss_fn exists.
        self.drains_at_optim: list = []
        self.optim = SimpleNamespace(
            optimizers=[], **({"lr_schedulers": lr_schedulers} if lr_schedulers else {})
        )
        self._loss_return = torch.tensor(2.5) if loss is None else loss
        self._loss_metrics_return = (
            [[{"loss/grpo": 1.0}]] if loss_metrics is None else loss_metrics
        )
        self._grad_norm_return = torch.tensor(0.5) if grad_norm is None else grad_norm
        self.state_dict_adapter = object()
        self._ckpt_root = ckpt_root
        self._restored_resume = restored_resume
        self.model_parts = [
            _FakeModelPart(
                {"layers.0.attn.weight": object()},
                named_parameters=named_parameters,
            )
        ]
        self.calls: list[tuple] = []
        self.extra_states = None
        self.loaded_checkpoint = False
        self.closed = 0
        self.saved_resume_values: list = []
        self.fail_forward: Exception | None = None
        self.fail_optim: Exception | None = None
        self.fail_save: Exception | None = None

    # -- upstream TrainingEngine call surface -------------------------------
    def initialize(self, *, hf_assets_path, extra_states=None, create_seed_checkpoint=False):
        self.calls.append(("initialize", hf_assets_path))
        self.extra_states = dict(extra_states or {})
        # Snapshot the freeze state at the real moment of engine.initialize:
        # tests prove the explicit freeze landed BEFORE the optimizer is built.
        self.param_flags_at_initialize = {
            fqn: param.requires_grad
            for part in self.model_parts
            for fqn, param in part.named_parameters()
        }
        if self._restored_resume is not None:
            self.extra_states["resume"].loaded = dict(self._restored_resume)

    def load_checkpoint(self):
        self.calls.append(("load_checkpoint",))
        self.loaded_checkpoint = True

    def forward_backward(
        self, *, microbatch_groups, global_loss_token_counts, global_routing_token_counts
    ):
        self.calls.append(
            ("forward_backward", microbatch_groups, global_loss_token_counts, global_routing_token_counts)
        )
        if self.fail_forward is not None:
            raise self.fail_forward
        # Eager non-PP contract: the engine reads self.loss_fn dynamically per
        # microbatch, exactly like the upstream _forward_backward_body. Leaves
        # carrying pred/labels/loss_kwargs drive one real loss call each.
        if self.loss_fn is not None:
            for group in microbatch_groups:
                for microbatch in group:
                    if getattr(microbatch, "pred", None) is None:
                        continue
                    self.loss_fn_calls += 1
                    self.loss_fn(
                        microbatch.pred,
                        microbatch.labels,
                        **microbatch.loss_kwargs,
                    )
        return SimpleNamespace(
            loss=self._loss_return,
            num_flops=0,
            loss_metrics=self._loss_metrics_return,
        )

    def optim_step(self):
        self.calls.append(("optim_step",))
        self.drains_at_optim.append(getattr(self.loss_fn, "num_drains", None))
        if self.fail_optim is not None:
            raise self.fail_optim
        self.num_completed_steps += 1
        return self._grad_norm_return  # grad norm, as upstream engine.optim_step

    def save_checkpoint(self, *, last_step: bool = False):
        self.calls.append(("save_checkpoint", last_step))
        # Snapshot the mirrored resume state exactly as a real checkpointer
        # would persist it: the value at save time must be the TARGET version.
        state = self.extra_states.get("resume") if self.extra_states else None
        self.saved_resume_values.append(getattr(state, "value", None))
        if self.fail_save is not None:
            raise self.fail_save
        if self._ckpt_root is not None:
            # Simulate the DCP step checkpoint directory the real
            # CheckpointManager creates ({ckpt_subdir}/step-{N}, upstream
            # checkpointer/base.py::_create_checkpoint_id).
            Path(self._ckpt_root).mkdir(parents=True, exist_ok=True)
            (Path(self._ckpt_root) / f"step-{self.num_completed_steps}").mkdir(
                exist_ok=True
            )
        return True

    def close(self):
        self.calls.append(("close",))
        self.closed += 1


class _FakeMicrobatch:
    def __init__(self, tag: str, *, pred=None, labels=None, loss_kwargs=None):
        self.tag = tag
        self.preprocessed = 0
        self.pred = pred
        self.labels = labels
        self.loss_kwargs = loss_kwargs
        for field in ("temperature", "advantages", "loss_mask"):
            setattr(self, field, (loss_kwargs or {}).get(field))
        self.generator_logprobs = (
            loss_kwargs.get("generator_logprobs") if loss_kwargs is not None else None
        )

    def preprocess_images(self):
        self.preprocessed += 1
        return self


class _FakeMeanPartial:
    """Mean MetricValue stand-in: ``.value`` is the summed observations, ``.count`` the count."""

    def __init__(self, total: float, count: float):
        self.value = total
        self.count = count


class _FakeBatchMetric:
    """One upstream ``metrics.Metric`` stand-in (NoReduce rides a plain float value)."""

    def __init__(self, key: str, value):
        self.key = key
        self.value = value


class _FakeBatch:
    """One packed step batch: [group][microbatch][dp_rank] leaves."""

    def __init__(
        self,
        index: int,
        dp_degree: int = 1,
        *,
        num_groups: int = 1,
        metrics=None,
        loss_token_counts=None,
        routing_token_counts=None,
        microbatch_payloads=None,
    ):
        self.microbatch_groups = [
            [
                [
                    _FakeMicrobatch(
                        f"mb{index}-g{group}-d{dp}",
                        **(microbatch_payloads[group] if microbatch_payloads else {}),
                    )
                    for dp in range(dp_degree)
                ]
            ]
            for group in range(num_groups)
        ]
        self.global_loss_token_counts = (
            f"loss-counts-{index}" if loss_token_counts is None else loss_token_counts
        )
        self.global_routing_token_counts = (
            f"routing-counts-{index}" if routing_token_counts is None else routing_token_counts
        )
        self.metrics = list(metrics) if metrics else []


class _FakeBatcher:
    """Records ``add_training_samples`` / release; emits one batch when full."""

    def __init__(
        self,
        num_prompts_per_train_step: int,
        dp_degree: int = 1,
        *,
        batch_metrics=None,
        batch_token_counts=None,
        microbatch_payloads=None,
    ):
        self.num_prompts_per_train_step = num_prompts_per_train_step
        self.dp_degree = dp_degree
        self._batch_metrics = batch_metrics
        self._batch_token_counts = batch_token_counts
        self._microbatch_payloads = microbatch_payloads
        self.added: list[object] = []
        self.released = 0
        self.last_batch: _FakeBatch | None = None
        self._pending = 0

    def add_training_samples(self, *, training_sample_group):
        self.added.append(training_sample_group)
        self._pending += 1
        batch = None
        if self._pending >= self.num_prompts_per_train_step:
            loss_counts = routing_counts = None
            if self._batch_token_counts is not None:
                loss_counts, routing_counts = self._batch_token_counts
            batch = _FakeBatch(
                len(self.added),
                dp_degree=self.dp_degree,
                num_groups=self.num_prompts_per_train_step,
                metrics=self._batch_metrics,
                loss_token_counts=loss_counts,
                routing_token_counts=routing_counts,
                microbatch_payloads=self._microbatch_payloads,
            )
            self.last_batch = batch
            self._pending = 0
        return batch, True

    async def maybe_release_oldest_batch(self):
        self.released += 1


class _FakeCompleteness:
    exported = ("language_model.block.0.weight",)
    frozen = ("vision_tower.blocks.0.weight",)
    missing = ()
    unexpected = ()


class _FakeWeightSource:
    """Stand-in for KimiHFWeightSource: records construction, fixed metadata."""

    instances: list[dict] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.iterations = 0
        type(self).instances.append(kwargs)

    @property
    def metadata(self):
        return [SimpleNamespace(name="language_model.block.0.weight")] * 3

    def iter_full(self):
        self.iterations += 1
        yield from ()

    def completeness(self):
        return _FakeCompleteness()


class _FakeTransferEngine:
    """Models the official vLLM 0.33.1 NCCL round, including its BARE
    ``finish_weight_update()`` (no label) — the label must come from the
    client's staged pending version. Like the real engine, ``send_weights``
    drives one full source ``iter_full()`` pass (the monitored publish pass)."""

    def __init__(self, fail: Exception | None = None):
        self.fail = fail
        self.send_calls = 0
        self.shutdown_calls = 0
        self.client = None
        self.source = None

    def send_weights(self):
        self.send_calls += 1
        if self.fail is not None:
            raise self.fail
        source = self.source
        iter_full = getattr(source, "iter_full", None)
        if callable(iter_full):
            for _name, _tensor in iter_full():
                pass  # the real NCCL engine broadcasts every yielded tensor
        client = self.client
        start = getattr(client, "start_weight_update", None)
        if callable(start):
            start()
            client.update_weights({})
            client.finish_weight_update()  # bare finish: vLLM 0.33.1 NCCL behavior

    def shutdown(self):
        self.shutdown_calls += 1


class _FakeInnerWeightClient:
    """titaninfra VLLMWeightClient shape (mismatched protocol names).

    Sync on purpose: the official vLLM ``VLLMWeightSyncClient`` protocol is
    synchronous (the NCCL engine drives it from ``send_weights``), so the
    adapter bridging onto it is sync as well.
    """

    def __init__(self):
        self.calls: list[tuple] = []

    def init_transfer_engine(self, init_info):
        self.calls.append(("init_transfer_engine", init_info))

    def start_update(self):
        self.calls.append(("start_update",))

    def update_weights(self, update_info):
        self.calls.append(("update_weights", update_info))

    def finish_update(self, weight_version=None):
        self.calls.append(("finish_update", weight_version))


def _service_module():
    return sys.modules["titaninfra.rl.services.trainer"]


def _make_service(
    monkeypatch,
    tmp_path,
    *,
    config: RLConfig | None = None,
    num_completed_steps: int = 0,
    dp_size: int = 1,
    dp_rank: int = 0,
    transfer_fail: Exception | None = None,
    real_bridge: bool = False,
    named_parameters: dict | None = None,
    weight_client: object | None = None,
    restored_resume: dict | None = None,
    generator_configs: list | None = None,
    lr_values: dict | None = None,
    engine_loss=None,
    engine_loss_metrics=None,
    engine_grad_norm=None,
    batch_metrics=None,
    batch_token_counts=None,
    engine_loss_fn=None,
    engine_pp: int = 1,
    microbatch_payloads=None,
):
    """Build a RLTrainerService wired to recording fakes; returns all fakes."""
    ckpt_root = str(tmp_path / "rl-ckpt")
    if config is None:
        config = _config(train=_train(ckpt_subdir=ckpt_root))

    ckpt_dir = tmp_path / "hf-ckpt"
    ckpt_dir.mkdir(exist_ok=True)
    index = {
        "metadata": {},
        "weight_map": {
            "language_model.block.0.weight": "model-00001-of-00002.safetensors",
            "language_model.block.1.weight": "model-00001-of-00002.safetensors",
            "vision_tower.blocks.0.weight": "model-00002-of-00002.safetensors",
        },
    }
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    hf_ckpt_path = str(ckpt_dir)

    engine = _FakeEngine(
        num_completed_steps=num_completed_steps,
        dp_size=dp_size,
        dp_rank=dp_rank,
        named_parameters=named_parameters,
        ckpt_root=ckpt_root,
        restored_resume=restored_resume,
        loss=engine_loss,
        loss_metrics=engine_loss_metrics,
        grad_norm=engine_grad_norm,
        lr_schedulers=(
            _FakeLRSchedulers(lr_values, optim_steps_so_far=lambda: engine.num_completed_steps)
            if lr_values is not None
            else None
        ),
        loss_fn=engine_loss_fn,
        pp=engine_pp,
    )
    make_batcher = partial(
        _FakeBatcher,
        dp_degree=dp_size,
        batch_metrics=batch_metrics,
        batch_token_counts=batch_token_counts,
        microbatch_payloads=microbatch_payloads,
    )
    batcher = make_batcher(config.algorithm.num_prompts_per_step)
    transfer = _FakeTransferEngine(fail=transfer_fail)
    client = weight_client if weight_client is not None else object()
    bridge_calls: list[tuple] = []

    engine_factory_calls: list[tuple] = []
    batcher_factory_calls: list[dict] = []
    transfer_factory_calls: list[dict] = []
    client_factory_calls: list[object] = []
    qk_clip_calls: list[dict] = []

    def engine_factory(cfg, path):
        engine_factory_calls.append((cfg, path))
        return engine

    def batcher_factory(**kwargs):
        batcher_factory_calls.append(kwargs)
        # A short draw uses its own batcher sized to the admitted groups.
        prompts = kwargs["num_prompts_per_train_step"]
        return batcher if prompts == batcher.num_prompts_per_train_step else make_batcher(prompts)

    def weight_client_factory(generator_config):
        client_factory_calls.append(generator_config)
        return client

    def transfer_factory(*, backend, rank, client: object, source, generator_config, master_port=None):
        transfer_factory_calls.append(
            {
                "backend": backend,
                "rank": rank,
                "client": client,
                "source": source,
                "generator_config": generator_config,
                "master_port": master_port,
            }
        )
        transfer.client = client  # the fake NCCL round drives the real client
        transfer.source = source  # ... and one full monitored source pass
        return transfer

    def group_bridge(group, algorithm):
        bridge_calls.append((group, algorithm))
        return group  # identity: provenance (group_id) rides through verbatim

    module = _service_module()
    monkeypatch.setattr(module, "KimiHFWeightSource", _FakeWeightSource)

    def _record_qk_clip(*args, **kwargs):
        qk_clip_calls.append(
            {
                **kwargs,
                "engine_calls_so_far": [c[0] for c in engine.calls],
            }
        )

    monkeypatch.setattr(module, "register_qk_clip_hook", _record_qk_clip)
    monkeypatch.setattr("torch.distributed.destroy_process_group", lambda *a, **k: None)

    service_kwargs = dict(
        engine_factory=engine_factory,
        batcher_factory=batcher_factory,
        weight_client_factory=weight_client_factory,
        transfer_factory=transfer_factory,
    )
    if not real_bridge:
        service_kwargs["group_bridge"] = group_bridge
    if generator_configs is not None:
        service_kwargs["generator_configs"] = generator_configs
    service = RLTrainerService(
        config,
        hf_ckpt_path,
        **service_kwargs,
    )
    return SimpleNamespace(
        service=service,
        config=config,
        hf_ckpt_path=hf_ckpt_path,
        engine=engine,
        batcher=batcher,
        transfer=transfer,
        weight_client=client,
        bridge_calls=bridge_calls,
        engine_factory_calls=engine_factory_calls,
        batcher_factory_calls=batcher_factory_calls,
        transfer_factory_calls=transfer_factory_calls,
        client_factory_calls=client_factory_calls,
        qk_clip_calls=qk_clip_calls,
        ckpt_root=ckpt_root,
    )


def _initialize(fakes):
    _run(fakes.service.initialize())
    return fakes


def _assert_ordered_subsequence(kinds: list[str], required: list[str]) -> None:
    """``required`` occurs in ``kinds`` in order, each exactly once."""
    position = 0
    for kind in kinds:
        if position < len(required) and kind == required[position]:
            position += 1
    assert position == len(required), f"{required} not an ordered subsequence of {kinds}"


# ---------------------------------------------------------------------------
# Import discipline: heavy backends load lazily, never at module import
# ---------------------------------------------------------------------------


def test_module_import_does_not_load_torchtitan_or_vllm():
    """Importing the service module must not pull heavy backends — checked in
    a fresh interpreter so this stays order-independent (other tests in this
    file legitimately import torchtitan through the real training bridge)."""
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys\n"
        "import titaninfra.rl.services.trainer\n"
        "banned = ('torchtitan', 'vllm', 'torchstore', 'verl')\n"
        "loaded = [name for name in banned if name in sys.modules]\n"
        "assert not loaded, f'heavy backends loaded at import time: {loaded}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout


# ---------------------------------------------------------------------------
# Real-path wiring (static): GRPOLoss + in-process Batcher + official transfer
# ---------------------------------------------------------------------------


def _service_source_path() -> Path:
    spec = importlib.util.find_spec("titaninfra.rl.services.trainer")
    assert spec is not None and spec.origin, "titaninfra.rl.services.trainer module missing"
    return Path(spec.origin)


def _function_node(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in the service module")


def _names_in(node: ast.AST) -> set[str]:
    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)
    }
    # Keyword arguments are not Name/Attribute nodes (``clip_eps=...`` is an
    # ast.keyword whose arg is the string "clip_eps"); collect them explicitly.
    names |= {
        keyword.arg for keyword in ast.walk(node) if isinstance(keyword, ast.keyword) and keyword.arg
    }
    return names


def test_real_engine_factory_wires_titaninfra_engine_and_grpo_loss():
    tree = ast.parse(_service_source_path().read_text(encoding="utf-8"), filename="trainer.py")
    factory = _function_node(tree, "_default_engine_factory")
    names = _names_in(factory)
    # The engine base is selected by the replay-aware helper (R3 Task 4): the
    # shared base lives there, the factory consumes the selection.
    helper_names = _names_in(_function_node(tree, "_select_engine_base"))
    assert "_select_engine_base" in names
    assert "TrainingEngine" in helper_names, "must reuse titaninfra.engine.train_step.TrainingEngine"
    assert "_default_loss_config" in names
    loss_names = _names_in(_function_node(tree, "_default_loss_config"))
    assert "GRPOLoss" in loss_names, "must wire the upstream GRPOLoss"
    assert "clip_eps" in loss_names, "must pass the recipe clip_epsilon into GRPOLoss.Config"
    # The service drives the engine directly: no root Trainer.train loop, no RL
    # dataloader, no external-RL-framework/torchstore transport.
    assert "OfflineTrainer" not in names
    assert "build_dataloader" not in names
    assert "torchstore" not in names and "verl" not in names


def _dotted_name(call: ast.Call) -> str:
    func = call.func
    parts: list[str] = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if isinstance(func, ast.Name):
        parts.append(func.id)
    return ".".join(reversed(parts))


def _calls_named(function_node: ast.FunctionDef, dotted_suffix: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(function_node)
        if isinstance(node, ast.Call) and _dotted_name(node).endswith(dotted_suffix)
    ]


def test_precision_goes_to_the_engine_constructor_not_engine_config():
    """Regression for run 20261128_113220 (real TypeError): upstream
    ``TrainingEngine.Config`` has no precision field; precision is a separate
    keyword-only constructor argument. Guard both positions statically."""
    tree = ast.parse(_service_source_path().read_text(encoding="utf-8"), filename="trainer.py")
    factory = _function_node(tree, "_default_engine_factory")

    config_calls = [
        call
        for call in _calls_named(factory, "Config")
        if _dotted_name(call) == "TorchTitanTrainingEngine.Config"
    ]
    assert config_calls, "TorchTitanTrainingEngine.Config call not found in the real factory"
    assert all(
        keyword.arg != "precision" for keyword in config_calls[0].keywords
    ), "precision must not be passed to TrainingEngine.Config (no such field)"

    constructor_calls = _calls_named(factory, "engine_cls")
    assert len(constructor_calls) == 1, "engine construction must be a single call site"
    assert any(
        keyword.arg == "precision" for keyword in constructor_calls[0].keywords
    ), "precision must be passed to the engine constructor"


def test_real_engine_factory_omits_optimizer_groups_for_frozen_params():
    """Regression for run 20261128_114016: after requires_grad=False, upstream
    rejects a freeze_params pattern because no trainable parameter remains for
    its lr=0 group. RL freeze_params select the gradient-stop hook only."""
    tree = ast.parse(_service_source_path().read_text(encoding="utf-8"), filename="trainer.py")
    factory = _function_node(tree, "_default_engine_factory")
    freeze_group_loops = [
        loop
        for loop in ast.walk(factory)
        if isinstance(loop, (ast.For, ast.AsyncFor))
        and any(
            isinstance(child, ast.Attribute) and child.attr == "freeze_params"
            for child in ast.walk(loop.iter)
        )
    ]
    assert not freeze_group_loops, (
        "RL must not create lr=0 optimizer groups from freeze_params: "
        "the parameters are already excluded by requires_grad=False"
    )


def test_upstream_engine_signature_keeps_precision_out_of_config():
    """Tie the placement to the installed upstream (fresh interpreter, so the
    in-process lazy-import assertions stay order-independent): Config has no
    precision field, the constructor takes it keyword-only alongside
    model_config / max_num_documents / output_dir."""
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import dataclasses, inspect\n"
        "from torchtitan.training_engine import TrainingEngine\n"
        "fields = {f.name for f in dataclasses.fields(TrainingEngine.Config)}\n"
        "assert 'precision' not in fields, fields\n"
        "params = inspect.signature(TrainingEngine.__init__).parameters\n"
        "assert 'precision' in params, params\n"
        "assert params['precision'].kind is inspect.Parameter.KEYWORD_ONLY\n"
        "for name in ('config', 'model_config', 'max_num_documents', 'output_dir'):\n"
        "    assert name in params, name\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_real_batcher_factory_uses_inprocess_rdma_none_config():
    tree = ast.parse(_service_source_path().read_text(encoding="utf-8"), filename="trainer.py")
    factory = _function_node(tree, "_default_batcher_factory")
    for node in ast.walk(factory):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "rdma_min_tensor_bytes":
                    assert isinstance(keyword.value, ast.Constant) and keyword.value.value is None, (
                        "the RL Batcher must run in-process: rdma_min_tensor_bytes=None"
                    )
                    return
    raise AssertionError("Batcher.Config built without an explicit rdma_min_tensor_bytes=None")


def test_real_batcher_factory_selects_expert_replay_subclass_only_when_enabled():
    tree = ast.parse(_service_source_path().read_text(encoding="utf-8"), filename="trainer.py")
    factory = _function_node(tree, "_default_batcher_factory")
    names = _names_in(factory)
    assert "ExpertReplayBatcher" in names, (
        "the real factory must build the ExpertReplayBatcher config when replay is enabled"
    )
    pops_expert_replay = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "pop"
        and any(isinstance(arg, ast.Constant) and arg.value == "expert_replay" for arg in node.args)
        for node in ast.walk(factory)
    )
    assert pops_expert_replay, (
        "the real factory must pop the optional 'expert_replay' kwarg so the "
        "disabled path keeps the exact legacy kwargs"
    )


def _expert_replay_config(ckpt_root: str) -> RLConfig:
    """The recipe with R3 expert replay enabled (prefix caching is a hard
    vLLM prerequisite pinned by RLConfig)."""
    return _config(
        algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=True)),
        generator=RLGeneratorConfig(
            base_url="http://127.0.0.1:18090",
            stop_token_ids=(163586,),
            policy_version=0,
            expected_weight_version="default",
            seed=42,
            enable_prefix_caching=True,
        ),
        train=_train(ckpt_subdir=ckpt_root),
    )


def test_initialize_omits_expert_replay_kwarg_when_replay_is_disabled(monkeypatch, tmp_path):
    fakes = _initialize(_make_service(monkeypatch, tmp_path))

    kwargs = fakes.batcher_factory_calls[0]
    assert "expert_replay" not in kwargs


def test_initialize_and_partial_batch_carry_the_expert_replay_spec_when_enabled(
    monkeypatch, tmp_path
):
    fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            config=_expert_replay_config(str(tmp_path / "rl-ckpt")),
        )
    )

    kwargs = fakes.batcher_factory_calls[0]
    assert kwargs["expert_replay"] == fakes.config.algorithm.expert_replay

    # A partial batch rebuilds the batcher from the same kwargs: the subclass
    # selection must survive the reduced num_prompts_per_train_step.
    partial = _FakeBatcher(num_prompts_per_train_step=1)
    factory_calls: list[dict] = []

    def batcher_factory(**factory_kwargs):
        factory_calls.append(factory_kwargs)
        return partial

    fakes.service._batcher_factory = batcher_factory
    result = _run(fakes.service.train_with_metrics(_groups("g0"), expected_version=0))

    assert result.policy_version == 1
    assert factory_calls[0]["num_prompts_per_train_step"] == 1
    assert factory_calls[0]["expert_replay"] == fakes.config.algorithm.expert_replay


def test_real_transfer_factory_uses_official_vllm_trainer_factory():
    tree = ast.parse(_service_source_path().read_text(encoding="utf-8"), filename="trainer.py")
    factory = _function_node(tree, "_default_transfer_factory")
    names = _names_in(factory)
    assert "WeightTransferTrainerFactory" in names
    assert "trainer_init" in names


# ---------------------------------------------------------------------------
# initialize(): real call points, in order, exactly once
# ---------------------------------------------------------------------------


def test_initialize_constructs_engine_and_loads_checkpoint_in_order(monkeypatch, tmp_path):
    fakes = _make_service(monkeypatch, tmp_path)
    service = fakes.service

    assert _run(service.initialize()) is None

    assert fakes.engine_factory_calls == [(fakes.config, fakes.hf_ckpt_path)]
    calls = fakes.engine.calls
    kinds = [c[0] for c in calls]
    _assert_ordered_subsequence(kinds, ["initialize", "load_checkpoint"])
    assert [c[0] for c in calls].count("initialize") == 1
    assert [c[0] for c in calls].count("load_checkpoint") == 1
    assert calls[0] == ("initialize", fakes.hf_ckpt_path)  # hf_assets_path = hf_ckpt_path
    # No training happens during initialize.
    assert "forward_backward" not in kinds and "optim_step" not in kinds
    # The controller resume state rides the trainer checkpoint upstream-style.
    assert list(fakes.engine.extra_states) == ["resume"]
    assert fakes.engine.extra_states["resume"].loaded is None

    # Batcher built once, in-process, from the recipe's step shape.
    assert len(fakes.batcher_factory_calls) == 1
    kwargs = fakes.batcher_factory_calls[0]
    assert kwargs["rdma_min_tensor_bytes"] is None
    assert kwargs["num_prompts_per_train_step"] == fakes.config.algorithm.num_prompts_per_step
    assert kwargs["temperature"] == fakes.config.rollout.temperature
    assert kwargs["max_context_length"] == fakes.config.train.seq_len
    assert kwargs["dp_degree"] == fakes.engine.parallelism_context.dp_size
    assert kwargs["hf_assets_path"] == fakes.hf_ckpt_path

    # Loss wiring is checked statically above; import laziness has a separate
    # fresh-interpreter test so this integration test is order-independent.


def test_standard_engine_checks_execution_before_resume_without_monitoring(monkeypatch, tmp_path):
    from titaninfra.engine.pretrain import build_model_spec

    config = _config(model=_model(name="qwen2_5/debugmodel", attn_backend="varlen"), train=_train(freeze_params=[]))
    fakes = _make_service(monkeypatch, tmp_path, config=config)
    service, engine = fakes.service, fakes.engine
    service._engine_factory = None
    monkeypatch.setattr(_service_module(), "_default_engine_factory", lambda *args, **kwargs: engine)
    engine.model_config = build_model_spec(config.model, config.train)
    engine.checkpointer = SimpleNamespace()

    class ReachedLoad(Exception):
        pass

    def checked_load():
        assert engine.checkpointer._execution_tag
        raise ReachedLoad

    monkeypatch.setattr(engine, "load_checkpoint", checked_load)
    # Stop at the real resume boundary before any model-specific training setup.
    with pytest.raises(ReachedLoad):
        _run(service.initialize())


def _record_worker_startup(service, engine, tmp_path):
    engine.checkpointer = SimpleNamespace()
    state = {"rank": 0, "role": "trainer"}
    path = tmp_path / "run.json"
    service.monitoring_output = SimpleNamespace(
        directory=tmp_path,
        state=state,
        identity=SimpleNamespace(task="rl", run_id="test", attempt=0, config_digest="digest"),
        monitor=None,
        observe_checkpoint=None,
        persist=lambda: path.write_text(json.dumps(state)),
    )
    return path


def test_verified_layout_visible_after_initialize_before_first_publication(monkeypatch, tmp_path):
    from titaninfra.planning import layouts
    from titaninfra.planning.shapes import ShapeReport

    fakes = _make_service(monkeypatch, tmp_path, dp_size=2)
    service, engine = fakes.service, fakes.engine
    path = _record_worker_startup(service, engine, tmp_path)
    engine.parallelism_context.world_size = 2
    service._trainer_device_ids = ("0", "1")
    service._planned_shapes = ShapeReport(local_parameters=(2, 2))
    receipt = dict(rank=0, dp_shard_rank=0, local_parameters=2, status="pass")
    monkeypatch.setattr(_service_module(), "_trainer_device_rank", lambda config, ids: 0)
    monkeypatch.setattr(_service_module(), "_verify_trainer_placement", lambda *args: {"rank": 0})

    def verify(report, mesh, parts, *, rank):
        assert engine.loaded_checkpoint and parts is engine.model_parts
        assert report is service._planned_shapes and mesh.world_size == 2 and rank == 0
        assert "observed_layouts" not in json.loads(path.read_text())
        return receipt

    monkeypatch.setattr(layouts, "verify_parameter_layouts", verify)
    _run(service.initialize())
    archived = json.loads(path.read_text())
    assert archived["observed_layouts"] == receipt
    assert archived["trainer_placement"] == {"rank": 0}
    assert "model_snapshot" in archived


@pytest.mark.parametrize("standard", [True, False])
def test_only_the_standard_engine_archives_sanitized_bound_settings(monkeypatch, tmp_path, standard):
    config = _config(
        model=_model(reduce_dtype="bf16", fsdp_defer_gradient_reduction=True),
        train=_train(accelerator_graph="off", preprocess_microbatch_groups_lazily=True),
    )
    fakes = _make_service(monkeypatch, tmp_path, config=config)
    service, engine = fakes.service, fakes.engine
    if standard:
        service._engine_factory = None
        monkeypatch.setattr(_service_module(), "_default_engine_factory", lambda *args, **kwargs: engine)
    engine.config = SimpleNamespace(
        training=SimpleNamespace(
            disable_accelerator_graphs=True,
            accelerator_graph_per_microbatch_group=False,
            preprocess_microbatch_groups_lazily=True,
        ),
        parallelism=config.model.to_torchtitan_parallelism_config(),
        local_compile_regions=["PRIVATE"],
    )
    engine.precision = SimpleNamespace(dtype="float32", param_dtype="bfloat16", reduce_dtype="bfloat16")
    path = _record_worker_startup(service, engine, tmp_path)
    assert _run(service.initialize()) is None
    assert "trainer_performance" not in _run(service.resume_state())
    archived = json.loads(path.read_text())
    assert "model_snapshot" in archived
    if not standard:
        assert "trainer_performance" not in archived
        return
    receipt = archived["trainer_performance"]
    assert receipt["execution_source"] == "trainer_config"
    assert receipt["requested"]["reduce_dtype"] == "bf16"
    assert "PRIVATE" not in json.dumps(receipt)
    resolved = receipt["resolved"]
    assert resolved["compute_dtype"] == resolved["reduce_dtype"] == "bfloat16"
    assert resolved["master_dtype"] == "float32"
    assert resolved["disable_accelerator_graphs"] is True
    assert resolved["accelerator_graph_per_microbatch_group"] is False
    assert resolved["preprocess_microbatch_groups_lazily"] is True
    assert resolved["fsdp_defer_gradient_reduction"] is True


def test_deepep_verifies_initialized_engine_before_load_without_monitoring(monkeypatch, tmp_path):
    from titaninfra.engine import _deepep

    config = _config(
        model=_model(name="qwen3/debugmodel_moe", dp_shard=2, ep=2, ep_backend="deepep"),
        train=_train(freeze_params=[]),
    )
    fakes = _make_service(monkeypatch, tmp_path, config=config, dp_size=2)
    worker = {"visible_device_index": 0}

    def inspect(model, train, engine, observation):
        assert (model, train) == (config.model, config.train)
        assert engine is fakes.engine and observation is worker
        assert engine.calls[0][0] == "initialize" and not engine.loaded_checkpoint
        raise RuntimeError("simulated DeepEP binding mismatch")

    monkeypatch.setattr(_deepep, "check_deepep_worker", lambda: worker)
    monkeypatch.setattr(_deepep, "verify_deepep_engine", inspect)
    with pytest.raises(RuntimeError, match="simulated DeepEP binding mismatch"):
        _run(fakes.service.initialize())
    assert not fakes.engine.loaded_checkpoint


def test_initialize_skips_unconfigured_qk_clip(monkeypatch, tmp_path):
    plain = _initialize(_make_service(monkeypatch, tmp_path))
    assert plain.qk_clip_calls == []


@pytest.mark.parametrize(("logging", "collect"), [({}, True), ({"enabled": False}, False),
                                                ({"metrics": {"enabled": False}}, False)])
def test_initialize_registers_qk_clip_hook_only_when_configured(monkeypatch, tmp_path, logging, collect):
    config = _config(
        model=_model(name="qwen3/8B"),
        train=_train(
            optimizer={"name": "MuonAdamW", "muon_qk_clip_tau": 0.5},
            ckpt_subdir=str(tmp_path / "rl-ckpt"),
            logging=logging,
        ),
    )
    clipped = _initialize(_make_service(monkeypatch, tmp_path, config=config))
    assert len(clipped.qk_clip_calls) == 1
    assert clipped.qk_clip_calls[0]["collect_metrics"] is collect
    assert clipped.qk_clip_calls[0]["report_to_plugin"] is False
    assert clipped.qk_clip_calls[0]["tau"] == 0.5
    assert clipped.qk_clip_calls[0]["head_dim"] == 128
    # The hook lands after engine construction + checkpoint load (it needs the
    # optimizer and model_parts), mirroring pretrain's setup_training_hooks.
    assert "load_checkpoint" in clipped.qk_clip_calls[0]["engine_calls_so_far"]


def test_initialize_freezes_recipe_params_before_the_optimizer_exists(monkeypatch, tmp_path):
    """The explicit freeze lands BEFORE engine.initialize — that is where the
    upstream optimizer is built and claims requires_grad parameters — targets
    exactly the recipe patterns, and leaves every other parameter untouched."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    engine = fakes.engine
    # Captured at the moment engine.initialize ran:
    assert engine.param_flags_at_initialize["vision_tower.blocks.0.weight"] is False
    assert engine.param_flags_at_initialize["projector.mlp.weight"] is False
    assert engine.param_flags_at_initialize["layers.0.attn.weight"] is True
    # The flags also stick after initialize (the service re-reads requires_grad):
    flags_now = {
        fqn: param.requires_grad
        for part in engine.model_parts
        for fqn, param in part.named_parameters()
    }
    assert flags_now == engine.param_flags_at_initialize


def test_initialize_fails_when_a_freeze_pattern_matches_nothing(monkeypatch, tmp_path):
    """A freeze pattern matching no training parameter is a configuration
    error, caught before engine.initialize ever runs."""
    fakes = _make_service(
        monkeypatch,
        tmp_path,
        config=_config(train=_train(freeze_params=("nonexistent_module",))),
    )

    with pytest.raises(TrainerStateError, match="matched no training parameter"):
        _run(fakes.service.initialize())
    assert fakes.engine.calls == []


def test_initialize_fails_when_vision_parameters_are_trainable(monkeypatch, tmp_path):
    """Nominal-frozen vision/projector must not silently keep training. With no
    freeze in the recipe the post-initialize requires_grad re-read names them."""
    fakes = _make_service(
        monkeypatch,
        tmp_path,
        config=_config(train=_train(freeze_params=())),
        named_parameters={"projector.mlp.weight": True, "layers.0.attn.weight": True},
    )

    with pytest.raises(TrainerStateError, match="projector.mlp.weight"):
        _run(fakes.service.initialize())


def test_initialize_fails_when_vision_scope_covers_nothing(monkeypatch, tmp_path):
    """A model with no matched vision/projector parameters means the freeze
    configuration does not cover it — a loud gap, not a silent pass."""
    fakes = _make_service(
        monkeypatch,
        tmp_path,
        config=_config(train=_train(freeze_params=())),
        named_parameters={"layers.0.attn.weight": True},
    )

    with pytest.raises(TrainerStateError, match="does not cover"):
        _run(fakes.service.initialize())


@pytest.mark.parametrize(
    ("fused", "damage"),
    [
        (False, None),
        (True, None),
        (False, "untied"),
        (True, "untied"),
        (False, "load"),
        (True, "binding"),
        (False, "sparse"),
    ],
)
def test_private_qwen3_trainer_checks_single_file_before_its_first_publication(monkeypatch, tmp_path, damage, fused):
    from unittest.mock import Mock

    from tests.rl.public_config_fixtures import _generator
    from titaninfra.config import FusedSwiGLU, KernelConfig, RendererConfig
    from titaninfra.rl.backends import qwen3_weights
    from titaninfra.rl.services import kernel_binding
    from titaninfra.rl.weights.hf_source import ExportScope

    config = _config(
        model=_model(
            name="qwen3/0.6B", dp_shard=1, param_dtype="fp32", attn_backend="varlen", attn_mask_type="block_causal"
        ),
        renderer=RendererConfig(family="qwen3"),
        generator=_generator(
            stop_token_ids=(151645, 151643), enforce_eager=True, enable_prefix_caching=False, async_scheduling=False
        ),
        weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
        train=_train(freeze_params=()),
        resources=DisjointGPUConfig(trainer_gpus=1, generator_gpus=1, rollout_workers=1, max_concurrent_rollouts=8),
    )
    fakes = _make_service(
        monkeypatch, tmp_path, config=config, named_parameters={"layers.0.attention.wq.weight": True}
    )
    verify = Mock(return_value=None if damage == "binding" else {"rank": 0})
    def load_checkpoint():
        # Simulate a bad binding after preflight. Keep all admission checks live.
        if damage == "sparse":
            object.__setattr__(config, "weights", VLLMWeightConfig(backend="sparse_nccl"))
        return damage != "load"

    monkeypatch.setattr(kernel_binding, "verify_trainer_kernels", verify)
    monkeypatch.setattr(fakes.engine, "load_checkpoint", load_checkpoint)
    if fused:
        config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    scope = ExportScope(trainable_prefixes=("model.",), frozen_prefixes=(), revision=str(tmp_path / "hf-ckpt"))
    keys = ("model.embed_tokens.weight",)
    inventory = Mock(return_value=(scope, keys))
    if damage == "untied":
        inventory.side_effect = ValueError("untied checkpoint")
    monkeypatch.setattr(qwen3_weights, "qwen3_export_scope", inventory)
    (tmp_path / "hf-ckpt" / "model.safetensors.index.json").unlink()
    if damage in {"load", "binding", "sparse"}:
        reason = {"load": "loaded checkpoint", "binding": "kernel receipt", "sparse": "dense NCCL"}[damage]
        with pytest.raises(TrainerStateError, match=reason):
            _run(fakes.service.initialize())
        inventory.assert_not_called()
        assert not fakes.transfer_factory_calls
        return
    if damage == "untied":
        with pytest.raises(ValueError, match="untied checkpoint"):
            _run(fakes.service.initialize())
        assert not fakes.transfer_factory_calls
    else:
        from titaninfra.rl.weights.hf_source import KimiHFWeightSource

        # Exercise the real export source over a tiny tied state and a test adapter.
        weight = torch.ones(3, 2)
        part = fakes.engine.model_parts[0]
        part._tensors = {"tok_embeddings.weight": weight, "lm_head.weight": weight}

        def to_hf(state, **kwargs):
            return {keys[0]: state["tok_embeddings.weight"]} if "tok_embeddings.weight" in state else {}

        fakes.engine.state_dict_adapter = SimpleNamespace(to_hf=to_hf)
        monkeypatch.setattr(_service_module(), "KimiHFWeightSource", KimiHFWeightSource)
        sent = []
        original = KimiHFWeightSource.iter_full

        def record(source):
            for name, value in original(source):
                sent.append((name, value.clone()))
                yield name, value

        monkeypatch.setattr(KimiHFWeightSource, "iter_full", record)
        _initialize(fakes)
        _run(fakes.service.publish_weights(0))
        source = fakes.transfer_factory_calls[0]["source"]
        assert source.scope == scope
        assert source.completeness().exported == keys
        assert not source.completeness().frozen
        assert source.metadata[0].dtype == torch.bfloat16
        version = _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
        weight.fill_(2)
        _run(fakes.service.publish_weights(version))
        assert len(fakes.transfer_factory_calls) == 1
        assert [name for name, _ in sent] == list(keys) * 2
        for expected, (_, value) in enumerate(sent, start=1):
            torch.testing.assert_close(value, torch.full_like(weight, expected, dtype=torch.bfloat16))
    assert verify.call_count == (2 if fused else 0)
    inventory.assert_called_once_with(config.model, fakes.engine.model_parts, str(tmp_path / "hf-ckpt"))


def test_initialize_twice_and_use_before_initialize_are_errors(monkeypatch, tmp_path):
    fakes = _make_service(monkeypatch, tmp_path)
    with pytest.raises(TrainerStateError):
        _run(fakes.service.train(_groups("g0"), expected_version=0))
    with pytest.raises(TrainerStateError):
        _run(fakes.service.publish_weights(1))

    _initialize(fakes)
    with pytest.raises(TrainerStateError):
        _run(fakes.service.initialize())


# ---------------------------------------------------------------------------
# train(): stale guard, exactly one optimizer step, version only on success
# ---------------------------------------------------------------------------


def _admitted_groups(fakes) -> list[RolloutGroup]:
    return _groups("g0", "g1")


def test_train_advances_version_once_with_exact_engine_call_sequence(monkeypatch, tmp_path):
    fakes = _initialize(_make_service(monkeypatch, tmp_path, num_completed_steps=0))
    service, engine, batcher = fakes.service, fakes.engine, fakes.batcher

    version = _run(service.train(_admitted_groups(fakes), expected_version=0))

    assert version == 1 == engine.num_completed_steps
    # One group bridged per admitted group, in order; group provenance
    # survives the RolloutGroup -> TrainingSampleGroup conversion (Task 2).
    assert [g.group_id for g in batcher.added] == ["g0", "g1"]
    assert [call[0] for call in fakes.bridge_calls] == fakes.batcher.added
    assert all(call[1] is fakes.config.algorithm for call in fakes.bridge_calls)
    # Exactly one packed batch drove exactly one forward/backward + optim step,
    # with the batch's grids and token counts passed through verbatim.
    forward = [c for c in engine.calls if c[0] == "forward_backward"]
    assert len(forward) == 1
    # The engine receives only this rank's dp column: a 2D [group][microbatch]
    # grid sliced out of the packed [group][microbatch][dp_rank] batch, with
    # the selected leaves preprocessed and token counts passed through verbatim.
    sent_grid = forward[0][1]
    packed_grid = batcher.last_batch.microbatch_groups
    assert len(sent_grid) == len(packed_grid)
    assert sent_grid[0][0] is packed_grid[0][0][0]  # dp_rank 0 column, preprocess returns self
    assert sent_grid[0][0].preprocessed == 1
    assert forward[0][2] is batcher.last_batch.global_loss_token_counts
    assert forward[0][3] is batcher.last_batch.global_routing_token_counts
    kinds = [c[0] for c in engine.calls]
    _assert_ordered_subsequence(kinds, ["initialize", "load_checkpoint", "forward_backward", "optim_step"])
    assert "save_checkpoint" not in kinds  # the committed-barrier save is a separate owner call
    assert engine.calls[-1][0] == "optim_step"
    # The batcher buffer for the consumed batch is released exactly once.
    assert batcher.released == 1

    # A second step continues the chain; expected_version follows the last commit.
    version2 = _run(service.train(_admitted_groups(fakes), expected_version=1))
    assert version2 == 2 == engine.num_completed_steps
    assert [c[0] for c in engine.calls].count("optim_step") == 2
    assert batcher.released == 2
    assert "save_checkpoint" not in [c[0] for c in engine.calls]


def test_train_rejects_stale_or_future_expected_version(monkeypatch, tmp_path):
    # A service restored at step 3 has a committed sidecar behind it; version
    # guards apply on top of the restored committed version.
    ckpt_root = str(tmp_path / "rl-ckpt")
    _write_sidecar(ckpt_root, 3, _barrier_state(3, 6, 3))
    fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            num_completed_steps=3,
            restored_resume=_barrier_state(3, 6, 3),
        )
    )
    service, engine, batcher = fakes.service, fakes.engine, fakes.batcher

    with pytest.raises(StaleVersionError):
        _run(service.train(_admitted_groups(fakes), expected_version=2))  # stale
    with pytest.raises(StaleVersionError):
        _run(service.train(_admitted_groups(fakes), expected_version=4))  # future

    _assert_ordered_subsequence(
        [c[0] for c in engine.calls], ["initialize", "load_checkpoint"]
    )
    assert batcher.added == []
    assert engine.num_completed_steps == 3


def test_train_rejects_a_surplus_of_groups_instead_of_dropping_a_batch(monkeypatch, tmp_path):
    """More than num_prompts_per_step groups would form a second complete
    batch that the loop would silently overwrite — refuse before touching the
    batcher or the engine."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    service, engine, batcher = fakes.service, fakes.engine, fakes.batcher

    with pytest.raises(ValueError, match="num_prompts_per_step"):
        _run(service.train(_groups("g0", "g1", "g2"), expected_version=0))

    assert batcher.added == []
    assert not any(c[0] == "forward_backward" for c in engine.calls)
    assert engine.num_completed_steps == 0


def test_train_runs_a_partial_non_degenerate_batch_with_its_own_batcher(monkeypatch, tmp_path):
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    partial = _FakeBatcher(num_prompts_per_train_step=1)
    factory_calls = []

    def batcher_factory(**kwargs):
        factory_calls.append(kwargs)
        return partial

    fakes.service._batcher_factory = batcher_factory

    result = _run(
        fakes.service.train_with_metrics(_groups("g0"), expected_version=0)
    )

    assert result.policy_version == 1
    assert result.metrics["batch/num_groups"] == 1
    assert factory_calls[0]["num_prompts_per_train_step"] == 1
    assert fakes.batcher.added == []
    assert len(partial.added) == 1
    assert partial.released == 1


def test_train_rejects_an_empty_group_sequence(monkeypatch, tmp_path):
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    with pytest.raises(ValueError, match="at least one"):
        _run(fakes.service.train((), expected_version=0))
    assert fakes.engine.num_completed_steps == 0


@pytest.mark.parametrize("failure_point", ["forward", "optim"])
def test_train_failure_propagates_and_never_advances_version(monkeypatch, tmp_path, failure_point):
    fakes = _make_service(monkeypatch, tmp_path, num_completed_steps=0)
    boom = RuntimeError(f"{failure_point} exploded")
    if failure_point == "forward":
        fakes.engine.fail_forward = boom
    else:
        fakes.engine.fail_optim = boom
    _initialize(fakes)
    service, engine, batcher = fakes.service, fakes.engine, fakes.batcher

    with pytest.raises(RuntimeError) as exc_info:
        _run(service.train(_admitted_groups(fakes), expected_version=0))
    assert exc_info.value is boom

    assert engine.num_completed_steps == 0
    assert ("save_checkpoint", False) not in engine.calls
    assert batcher.released == 1  # released in a finally, even on failure
    # No version was committed: publishing the would-be version is stale.
    with pytest.raises(StaleVersionError):
        _run(service.publish_weights(1))
    # The service stays usable for a valid next step.
    if failure_point == "forward":
        engine.fail_forward = None
    else:
        engine.fail_optim = None
    assert _run(service.train(_admitted_groups(fakes), expected_version=0)) == 1


# ---------------------------------------------------------------------------
# train_with_metrics(): one committed step, manifest of real upstream signals
# ---------------------------------------------------------------------------


def test_train_with_metrics_returns_a_frozen_json_safe_manifest(monkeypatch, tmp_path):
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    result = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    assert isinstance(result, TrainStepResult)
    assert dataclasses.is_dataclass(result)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.policy_version = 99  # type: ignore[misc]
    assert result.policy_version == 1 == fakes.engine.num_completed_steps
    # The manifest is JSON-safe by construction (nulls, numbers, string keys).
    json.dumps(result.metrics)


@pytest.mark.parametrize("enabled", [False, True], ids=["default", "enabled"])
def test_train_with_metrics_scopes_muon_runtime_probe_to_optimizer(monkeypatch, tmp_path, enabled):
    from titaninfra.optimizers import muon

    fakes = _make_service(monkeypatch, tmp_path, dp_size=2, dp_rank=1)
    if enabled:
        # Exercise the probe lifetime on the recording engine. The fake policy
        # is not a valid Mini recipe, so leave production recipe validation intact.
        monkeypatch.setitem(fakes.service._plan.rl.__dict__, "inkling2_muon_runtime_probe", True)
    engine = fakes.engine
    events = []
    active = None
    forward_backward = engine.forward_backward
    optim_step = engine.optim_step
    release = fakes.batcher.maybe_release_oldest_batch

    @contextmanager
    def observe():
        nonlocal active
        events.append("probe_enter")
        active = {}
        try:
            yield active
        finally:
            active = None
            events.append("probe_exit")

    def forward(*args, **kwargs):
        assert active is None
        events.append("forward_backward")
        return forward_backward(*args, **kwargs)

    def optimize():
        events.append("optim_step")
        assert (active is not None) is enabled
        if active is not None:
            active.update(matrix=False, batched_experts=True)
        return optim_step()

    async def release_batch():
        assert active is None
        events.append("release")
        await release()

    monkeypatch.setattr(muon, "observe_muon_ns_runtime", observe)
    monkeypatch.setattr(engine, "forward_backward", forward)
    monkeypatch.setattr(engine, "optim_step", optimize)
    monkeypatch.setattr(fakes.batcher, "maybe_release_oldest_batch", release_batch)
    monkeypatch.setenv("RANK", "3")
    fakes = _initialize(fakes)

    result = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))
    assert result.policy_version == engine.num_completed_steps == 1
    key = "diagnostics/muon_ns_runtime"
    if enabled:
        assert events == ["forward_backward", "probe_enter", "optim_step", "probe_exit", "release"]
        assert json.loads(result.metrics[key]) == {
            "rank": 3,
            "version": 1,
            "matrix": False,
            "batched_experts": True,
        }
    else:
        assert events == ["forward_backward", "optim_step", "release"]
        assert key not in result.metrics


def test_train_with_metrics_extracts_loss_microbatch_metrics_and_grad_norm(monkeypatch, tmp_path):
    """The signals the old train() dropped now land in the manifest: the step
    loss, the per-microbatch upstream loss metrics under their original keys,
    and the grad norm the optimizer step returned."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    result = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    # The existing fake engine returns loss=2.5, loss_metrics=[[{"loss/grpo": 1.0}]],
    # grad_norm=0.5 — all of these were computed by the single real step.
    assert result.metrics["loss"] == 2.5
    # "loss/grpo" has no recognized aggregation suffix: it stays per-microbatch.
    assert result.metrics["loss/grpo"] == [1.0]
    assert result.metrics["per_microbatch_keys"] == ["loss/grpo"]
    assert result.metrics["grad_norm"] == 0.5
    assert result.metrics["nonfinite_keys"] == []
    # Exactly one forward/backward + one optim step produced them.
    kinds = [c[0] for c in fakes.engine.calls]
    assert kinds.count("forward_backward") == 1
    assert kinds.count("optim_step") == 1
    assert fakes.batcher.released == 1


def test_train_with_metrics_combines_microbatch_scalars_by_upstream_key_rules(monkeypatch, tmp_path):
    """Every original upstream key is preserved verbatim; across microbatches
    (and groups) each key combines with the upstream
    ``combine_microbatch_metrics`` rules: /max keys max, /mean/frac keys sum
    their pre-normalized shares."""
    loss_metrics = [
        [{"loss/mean": torch.tensor(0.5), "trainer/entropy/mean": torch.tensor(0.5)}],
        [{"loss/mean": torch.tensor(0.25), "bit_wise/logprob_diff/max": torch.tensor(0.7)}],
    ]
    fakes = _initialize(
        _make_service(monkeypatch, tmp_path, engine_loss_metrics=loss_metrics)
    )
    result = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    assert result.metrics["loss/mean"] == 0.75  # pre-normalized shares sum
    assert result.metrics["trainer/entropy/mean"] == 0.5
    assert result.metrics["bit_wise/logprob_diff/max"] == pytest.approx(0.7)  # float32 tensor


def test_train_with_metrics_unknown_suffix_keys_stay_per_microbatch(monkeypatch, tmp_path):
    """Keys with no recognized aggregation rule never masquerade as one
    global scalar: the manifest carries the ordered per-microbatch values
    and lists them under per_microbatch_keys."""
    loss_metrics = [
        [{"reward/std": 0.4, "loss/mean": 0.5}],
        [{"reward/std": 0.8, "loss/mean": 0.5}],
    ]
    fakes = _initialize(
        _make_service(monkeypatch, tmp_path, engine_loss_metrics=loss_metrics)
    )
    result = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    assert result.metrics["reward/std"] == [0.4, 0.8]
    assert result.metrics["loss/mean"] == 1.0  # known rule still combines
    assert result.metrics["per_microbatch_keys"] == ["reward/std"]


def test_train_with_metrics_reads_the_lrs_before_the_scheduler_advances(monkeypatch, tmp_path):
    """The LRs in the manifest are the ones this step actually used: read from
    engine.optim.lr_schedulers.get_metrics() BEFORE engine.optim_step()
    advances the scheduler (upstream torchtitan rl Trainer contract)."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path, lr_values={"lr/AdamW": 0.001}))
    lr_schedulers = fakes.engine.optim.lr_schedulers

    result = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    assert lr_schedulers.calls == [0]  # one read, taken while 0 steps were completed
    assert result.metrics["lr/AdamW"] == 0.001


def test_train_with_metrics_omits_signals_the_fakes_cannot_serve(monkeypatch, tmp_path):
    """Nothing is fabricated: the existing fakes expose no LR scheduler, no
    batch.metrics list, and string token counts — the manifest carries no
    lr/* keys, no loss/routing token counts, and no train_batch/* records,
    while the step still commits and the packed group count (a real grid
    dimension) is the one batch statistic that does exist."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    result = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    assert result.policy_version == 1
    assert not any(key.startswith("lr/") for key in result.metrics)
    assert "batch/num_loss_tokens" not in result.metrics
    assert "batch/num_routing_tokens" not in result.metrics
    assert not any(key.startswith("train_batch/") for key in result.metrics)


def test_train_with_metrics_records_batch_statistics_and_batch_metrics(monkeypatch, tmp_path):
    """Batch stats come only from safely-readable surfaces: the packed group
    count, the global loss/routing token counters (summed), and the batch's
    own metrics list (a Mean partial reports value/count, NoReduce verbatim)."""
    batch_metrics = [
        _FakeBatchMetric("train_batch/padding_frac", 0.25),
        _FakeBatchMetric("rollout/num_samples", _FakeMeanPartial(8.0, 2)),
    ]
    fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            batch_metrics=batch_metrics,
            batch_token_counts=(torch.tensor([8]), torch.tensor([22])),
        )
    )
    result = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    assert result.metrics["batch/num_groups"] == 2  # one packed group per admitted group
    assert result.metrics["batch/num_loss_tokens"] == 8
    assert result.metrics["batch/num_routing_tokens"] == 22
    seconds = result.metrics["compute/forward_backward_s"] + result.metrics["compute/optimizer_s"]
    assert seconds > 0
    assert result.metrics["compute/tokens_per_second"] == pytest.approx(22 / seconds)
    assert result.metrics["train_batch/padding_frac"] == 0.25
    assert result.metrics["rollout/num_samples"] == 4.0  # Mean partial: 8.0 / 2


def test_train_with_metrics_nonfinite_scalars_become_null_and_are_listed(monkeypatch, tmp_path):
    """Non-finite values never serialize as NaN/Infinity and are never silently
    written as 0: they become JSON null and their keys are listed explicitly."""
    loss_metrics = [
        [{"loss/mean": torch.tensor(float("nan")), "trainer/entropy/mean": 0.5}],
        [{"loss/mean": torch.tensor(1.0), "trainer/entropy/mean": 0.7}],
    ]
    fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            engine_loss_metrics=loss_metrics,
            engine_grad_norm=torch.tensor(float("inf")),
        )
    )
    result = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    assert result.metrics["loss/mean"] is None  # any non-finite observation contaminates the key
    assert result.metrics["trainer/entropy/mean"] == 1.2  # finite shares still sum
    assert result.metrics["grad_norm"] is None
    assert result.metrics["loss"] == 2.5
    assert sorted(result.metrics["nonfinite_keys"]) == ["grad_norm", "loss/mean"]
    json.dumps(result.metrics)  # no NaN/Infinity anywhere


def test_train_with_metrics_extraction_failure_never_reaches_the_optimizer(monkeypatch, tmp_path):
    """Metric extraction is ordered before the optimizer commit: a conversion
    failure propagates with the version un-advanced and the batch released,
    and the service stays usable for a clean retry."""
    fakes = _initialize(
        _make_service(monkeypatch, tmp_path, engine_loss_metrics=[[{"loss/mean": object()}]])
    )
    service, engine, batcher = fakes.service, fakes.engine, fakes.batcher

    with pytest.raises(TypeError):
        _run(service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    assert engine.num_completed_steps == 0
    assert [c[0] for c in engine.calls].count("optim_step") == 0
    assert batcher.released == 1
    # Retry after the fake heals: exactly one forward/backward + one optim step.
    engine._loss_metrics_return = [[{"loss/grpo": 1.0}]]
    result = _run(service.train_with_metrics(_admitted_groups(fakes), expected_version=0))
    assert result.policy_version == 1


def test_train_with_metrics_post_commit_grad_norm_failure_is_loud_and_committed(
    monkeypatch, tmp_path
):
    """The only extraction after the commit is the grad-norm conversion; if it
    hard-fails the error names the committed version and the service records
    the commit — retraining the old version must be rejected, never
    double-step."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path, engine_grad_norm=object()))
    service, engine = fakes.service, fakes.engine

    with pytest.raises(TrainerStateError, match="committed"):
        _run(service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    assert engine.num_completed_steps == 1
    assert service._version == 1  # the commit is knowable, not ambiguous
    with pytest.raises(StaleVersionError):
        _run(service.train_with_metrics(_admitted_groups(fakes), expected_version=0))
    receipt = _run(service.publish_weights(1))
    assert receipt.policy_version == 1


def test_train_remains_an_int_returning_compatibility_wrapper(monkeypatch, tmp_path):
    """train() keeps its exact old contract (int return) and still costs
    exactly one forward/backward + one optim step per call."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    service, engine = fakes.service, fakes.engine

    version = _run(service.train(_admitted_groups(fakes), expected_version=0))
    assert isinstance(version, int)
    assert version == 1

    result = _run(service.train_with_metrics(_admitted_groups(fakes), expected_version=1))
    assert isinstance(result, TrainStepResult)
    assert result.policy_version == 2
    kinds = [c[0] for c in engine.calls]
    assert kinds.count("forward_backward") == 2
    assert kinds.count("optim_step") == 2


# ---------------------------------------------------------------------------
# DP column selection: the engine is a per-rank 2D consumer
# ---------------------------------------------------------------------------


def test_dp_rank_reads_mesh_local_rank_and_defaults_to_zero():
    module = _service_module()
    ranked = SimpleNamespace(parallelism_context=_FakeParallelismContext(dp_size=2, dp_rank=1))
    assert module._dp_rank(ranked) == 1
    disabled = SimpleNamespace(parallelism_context=SimpleNamespace(dp_enabled=False))
    assert module._dp_rank(disabled) == 0
    fallback = SimpleNamespace(parallelism_context=SimpleNamespace(dp_rank=3))
    assert module._dp_rank(fallback) == 3


@pytest.mark.parametrize("dp_rank", [0, 1])
def test_train_preprocesses_only_the_local_dp_column(monkeypatch, tmp_path, dp_rank):
    """The packed grid is [group][microbatch][dp_rank]; the service slices
    ``row[dp_rank]`` per upstream controller and preprocesses only the selected
    leaves — the sibling column's leaves are never touched and the whole grid
    is never forwarded."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path, dp_size=2, dp_rank=dp_rank))
    service, engine, batcher = fakes.service, fakes.engine, fakes.batcher

    version = _run(service.train(_admitted_groups(fakes), expected_version=0))

    assert version == 1
    forward = [c for c in engine.calls if c[0] == "forward_backward"]
    assert len(forward) == 1
    sent = forward[0][1]
    packed = batcher.last_batch.microbatch_groups
    other = 1 - dp_rank
    assert len(sent) == len(packed)  # groups preserved
    for g, sent_group in enumerate(sent):
        assert len(sent_group) == len(packed[g])  # microbatches preserved
        for m, leaf in enumerate(sent_group):
            assert leaf is packed[g][m][dp_rank]  # own column only
            assert leaf is not packed[g][m][other]
            assert leaf.preprocessed == 1
            assert packed[g][m][other].preprocessed == 0  # foreign leaf untouched
    assert forward[0][2] is batcher.last_batch.global_loss_token_counts
    assert forward[0][3] is batcher.last_batch.global_routing_token_counts
    assert batcher.released == 1


# ---------------------------------------------------------------------------
# Group bridge: real Task 2 conversion (group_advantages + rollout_to_training_sample)
# ---------------------------------------------------------------------------


def test_default_group_bridge_builds_real_upstream_samples():
    """The default bridge converts via ``group_advantages`` (current GRPOConfig)
    and ``rollout_to_training_sample``: an upstream TrainingSampleGroup with
    deterministic caller-supplied indices and GRPO advantages on completion."""
    from torchtitan.rl.rollout.types import RolloutTurnID
    from torchtitan.rl.trainer.training_sample_builder import TrainingSampleGroup

    module = _service_module()
    algorithm = _config().algorithm
    group = _trainable_group("g0", rewards=(1.0, 0.0))

    converted = module._build_training_sample_group(group, algorithm, group_index=7)

    assert isinstance(converted, TrainingSampleGroup)
    assert converted.group_id == 7  # caller-allocated stable index, not a hash
    assert len(converted.training_samples) == 2
    first, second = converted.training_samples
    assert first.rollout_id == RolloutTurnID(group_id=7, rollout_id=0, turn_id=0)
    assert second.rollout_id == RolloutTurnID(group_id=7, rollout_id=1, turn_id=0)
    # prompt + original completion layout, completion-only loss mask
    assert first.token_ids.tolist() == [10, 11, 91, 17]
    assert first.loss_mask.tolist() == [False, False, True, True]
    # rewards (1, 0): mean 0.5, std 0.5 -> normalized advantages (+1, -1)
    assert float(first.advantage[0]) == 0.0
    assert float(first.advantage[2]) == pytest.approx(1.0)
    assert float(first.advantage[3]) == pytest.approx(1.0)
    assert float(second.advantage[2]) == pytest.approx(-1.0)
    # original behavior logprobs preserved on the completion only
    assert float(first.logprobs[0]) == 0.0
    assert float(first.logprobs[2]) == pytest.approx(-0.2)
    assert first.min_policy_version == 0 and first.max_policy_version == 0


def test_default_group_bridge_flattens_multi_turn_rollout_into_one_sample():
    """Continuous EXTEND chain through the real default bridge: one
    TrainingSample per rollout carrying every assistant span with the GRPO
    episode advantage, prompt/delta positions at zero."""
    from torchtitan.rl.rollout.types import RolloutTurnID
    from torchtitan.rl.trainer.training_sample_builder import TrainingSampleGroup

    module = _service_module()
    algorithm = _config().algorithm
    group = _multi_turn_trainable_group("g0", rewards=(1.0, 0.0))

    converted = module._build_training_sample_group(group, algorithm, group_index=7)

    assert isinstance(converted, TrainingSampleGroup)
    assert converted.group_id == 7
    assert len(converted.training_samples) == 2
    first, second = converted.training_samples
    assert first.rollout_id == RolloutTurnID(group_id=7, rollout_id=0, turn_id=0)
    assert second.rollout_id == RolloutTurnID(group_id=7, rollout_id=1, turn_id=0)
    # One continuous sample: P0 C0 delta C1 — the second prompt contributes
    # only prefix_len: (30,) then the final completion (92, 18).
    assert first.token_ids.tolist() == [10, 11, 91, 17, 30, 92, 18]
    assert first.loss_mask.tolist() == [False, False, True, True, False, True, True]
    assert float(first.logprobs[0]) == 0.0
    assert float(first.logprobs[2]) == pytest.approx(-0.2)
    assert float(first.logprobs[4]) == 0.0
    assert float(first.logprobs[5]) == pytest.approx(-0.4)
    # rewards (1, 0): mean 0.5, std 0.5 -> normalized advantages (+1, -1) on
    # EVERY assistant span of the episode.
    for position in (2, 3, 5, 6):
        assert float(first.advantage[position]) == pytest.approx(1.0)
    assert float(first.advantage[4]) == 0.0
    for position in (2, 3, 5, 6):
        assert float(second.advantage[position]) == pytest.approx(-1.0)
    assert first.min_policy_version == 0 and first.max_policy_version == 0


def test_default_group_bridge_returns_empty_group_without_advantage():
    """Zero-variance groups carry no trainable samples (upstream batcher
    semantics) but keep their allocated group index."""
    from torchtitan.rl.trainer.training_sample_builder import TrainingSampleGroup

    module = _service_module()
    algorithm = _config().algorithm
    group = _trainable_group("g0", rewards=(3.0, 3.0))

    converted = module._build_training_sample_group(group, algorithm, group_index=5)

    assert isinstance(converted, TrainingSampleGroup)
    assert converted.group_id == 5
    assert converted.training_samples == []
    assert converted.metrics == []


def test_default_group_bridge_consumes_attached_advantages_without_recomputing():
    """A group carrying controller-attached advantages is packed with exactly
    those values: the attached (-0.5, 0.5) differ from the GRPO recomputation
    (+1, -1) for rewards (1, 0), so any silent recomputation is visible."""
    module = _service_module()
    algorithm = _config().algorithm
    group = dataclasses.replace(
        _trainable_group("g0", rewards=(1.0, 0.0)), advantages=(-0.5, 0.5)
    )

    converted = module._build_training_sample_group(group, algorithm, group_index=7)

    first, second = converted.training_samples
    for position in (2, 3):
        assert float(first.advantage[position]) == pytest.approx(-0.5)
        assert float(second.advantage[position]) == pytest.approx(0.5)


def test_default_group_bridge_ppo_consumes_the_attached_batch_advantages():
    """PPO groups arrive with the batch-level advantages attached; the bridge
    packs them unchanged (group id, rollout indices and spans untouched)."""
    from torchtitan.rl.rollout.types import RolloutTurnID
    from torchtitan.rl.trainer.training_sample_builder import TrainingSampleGroup

    module = _service_module()
    group = dataclasses.replace(
        _trainable_group("g0", rewards=(1.0, 0.0)), advantages=(0.25, -0.75)
    )

    converted = module._build_training_sample_group(
        group, _ppo_algorithm(), group_index=3
    )

    assert isinstance(converted, TrainingSampleGroup)
    assert converted.group_id == 3
    first, second = converted.training_samples
    assert first.rollout_id == RolloutTurnID(group_id=3, rollout_id=0, turn_id=0)
    assert second.rollout_id == RolloutTurnID(group_id=3, rollout_id=1, turn_id=0)
    assert first.token_ids.tolist() == [10, 11, 91, 17]
    assert first.loss_mask.tolist() == [False, False, True, True]
    for position in (2, 3):
        assert float(first.advantage[position]) == pytest.approx(0.25)
        assert float(second.advantage[position]) == pytest.approx(-0.75)


def test_default_group_bridge_ppo_without_attached_advantages_fails_loudly():
    """A PPO group without attached advantages is missing the batch-level
    evidence: the bridge must raise instead of silently falling back to a
    group-local estimator that would change the algorithm."""
    module = _service_module()
    group = _trainable_group("g0", rewards=(1.0, 0.0))

    with pytest.raises(ValueError, match="batch-level advantages"):
        module._build_training_sample_group(group, _ppo_algorithm(), group_index=7)


def test_group_index_allocation_is_stable_and_monotonic(monkeypatch, tmp_path):
    fakes = _make_service(monkeypatch, tmp_path)
    allocate = fakes.service._group_index_for
    assert allocate("g0") == 0
    assert allocate("g0") == 0  # stable: same group_id, same index
    assert allocate("g1") == 1  # monotonic first-sight allocation
    assert allocate("g0") == 0
    assert allocate("g2") == 2


def test_train_with_real_group_bridge_converts_and_indexes_groups(monkeypatch, tmp_path):
    """End-to-end through the service (no injected bridge): the real Task 2
    conversion runs and group indices are allocated in admission order."""
    from torchtitan.rl.rollout.types import RolloutTurnID

    fakes = _initialize(_make_service(monkeypatch, tmp_path, real_bridge=True))

    groups = [_trainable_group("g0", (1.0, 0.0)), _trainable_group("g1", (2.0, 1.0))]
    version = _run(fakes.service.train(groups, expected_version=0))

    assert version == 1
    added = fakes.batcher.added
    assert [g.group_id for g in added] == [0, 1]  # allocation order, not hash
    first, second = added
    assert first.training_samples[0].rollout_id == RolloutTurnID(group_id=0, rollout_id=0, turn_id=0)
    assert first.training_samples[1].rollout_id == RolloutTurnID(group_id=0, rollout_id=1, turn_id=0)
    t0 = second.training_samples[0]
    assert t0.rollout_id.group_id == 1 and t0.rollout_id.rollout_id == 0
    # rewards (2, 1): mean 1.5, std 0.5 -> (+1, -1)
    assert float(t0.advantage[2]) == pytest.approx(1.0)
    assert float(second.training_samples[1].advantage[2]) == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# publish_weights(): one official send_weights transaction on every rank
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rank", [0, 1])
def test_publish_builds_source_once_and_sends_on_every_rank(monkeypatch, tmp_path, rank):
    monkeypatch.setenv("RANK", str(rank))
    fakes = _initialize(_make_service(monkeypatch, tmp_path, num_completed_steps=0))
    service, engine = fakes.service, fakes.engine

    version = _run(service.train(_admitted_groups(fakes), expected_version=0))
    receipt = _run(service.publish_weights(version))

    # One transfer engine built once; one send_weights per publish.
    assert fakes.client_factory_calls == [fakes.config.generator_for_replica()]
    assert len(fakes.transfer_factory_calls) == 1
    call = fakes.transfer_factory_calls[0]
    assert call["backend"] == "nccl"
    assert call["rank"] == rank  # every rank enters; no rank-0 gating in the service
    assert call["client"] is fakes.weight_client
    assert call["generator_config"] is fakes.client_factory_calls[0]
    source = call["source"]
    assert isinstance(source, _FakeWeightSource)
    # KimiHFWeightSource real call points.
    assert source.kwargs["adapter"] is engine.state_dict_adapter
    assert source.kwargs["transfer_dtype"] is torch.bfloat16
    assert "layers.0.attn.weight" in source.kwargs["state_dict"]
    assert set(source.kwargs["expected_hf_keys"]) == {
        "language_model.block.0.weight",
        "language_model.block.1.weight",
        "vision_tower.blocks.0.weight",
    }
    scope = source.kwargs["scope"]
    assert scope.trainable_prefixes == ("language_model.",)
    assert set(scope.frozen_prefixes) >= {"vision_tower.", "multi_modal_projector."}
    assert isinstance(scope.revision, str) and scope.revision

    assert fakes.transfer.send_calls == 1
    assert receipt.policy_version == version
    assert receipt.weight_version == str(version)
    assert receipt.backend == "nccl"
    assert receipt.num_parameters == len(source.metadata)
    assert receipt.sender_rank == rank
    assert receipt.timings["send_weights_s"] >= 0.0

    # Second publish reuses the same engine + source (replay, not rebuild).
    version2 = _run(service.train(_admitted_groups(fakes), expected_version=version))
    receipt2 = _run(service.publish_weights(version2))
    assert len(fakes.transfer_factory_calls) == 1
    assert fakes.transfer_factory_calls[0]["source"] is source
    assert fakes.transfer.send_calls == 2
    assert receipt2.policy_version == version2


def _two_generator_config(**overrides):
    return _config(resources=DisjointGPUConfig(trainer_gpus=2, generator_gpus=2), **overrides)


def test_publish_to_two_generators_uses_reused_channels_and_distinct_nccl_ports(monkeypatch, tmp_path):
    base_config = _two_generator_config(train=_train(ckpt_subdir=str(tmp_path / "rl-ckpt")))
    generator_configs = [
        base_config.generator_for_replica(index).model_copy(
            update={"base_url": f"http://127.0.0.1:{18090 + index}"}
        )
        for index in range(2)
    ]
    fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            config=base_config,
            generator_configs=generator_configs,
        )
    )
    service = fakes.service
    inners = [_FakeInnerWeightClient(), _FakeInnerWeightClient()]
    clients = [VLLMWeightSyncClientAdapter(inner) for inner in inners]
    engines = [_FakeTransferEngine(), _FakeTransferEngine()]
    ports: list[int] = []
    sources: list[object] = []

    def weight_client_factory(generator_config):
        index = generator_configs.index(generator_config)
        return clients[index]

    def transfer_factory(*, backend, rank, client, source, generator_config, master_port):
        index = generator_configs.index(generator_config)
        ports.append(master_port)
        sources.append(source)
        engines[index].client = client
        return engines[index]

    service._weight_client_factory = weight_client_factory
    service._transfer_factory = transfer_factory

    version = _run(service.train(_admitted_groups(fakes), expected_version=0))
    receipt = _run(service.publish_weights(version))

    assert receipt.num_generators == 2
    assert ports == [29500, 29501]
    assert sources[0] is sources[1]
    assert [engine.send_calls for engine in engines] == [1, 1]
    assert [inner.calls[-1] for inner in inners] == [
        ("finish_update", "1"),
        ("finish_update", "1"),
    ]

    version2 = _run(service.train(_admitted_groups(fakes), expected_version=version))
    _run(service.publish_weights(version2))
    assert ports == [29500, 29501]
    assert len(sources) == 2
    assert [engine.send_calls for engine in engines] == [2, 2]
    assert [inner.calls[-1] for inner in inners] == [
        ("finish_update", "2"),
        ("finish_update", "2"),
    ]

    _run(service.close())
    assert [engine.shutdown_calls for engine in engines] == [1, 1]


def test_publish_rejects_version_that_was_not_committed(monkeypatch, tmp_path):
    fakes = _initialize(_make_service(monkeypatch, tmp_path, num_completed_steps=0))
    service = fakes.service

    with pytest.raises(StaleVersionError):
        _run(service.publish_weights(1))  # nothing trained yet

    version = _run(service.train(_admitted_groups(fakes), expected_version=0))
    with pytest.raises(StaleVersionError):
        _run(service.publish_weights(version + 1))
    assert fakes.transfer.send_calls == 0


def _draft_service(monkeypatch, tmp_path, *, online, supervised=True):
    """Keep the real detached draft commit and receipt, without loading decoder weights."""
    from titaninfra.config.mtp import DSparkConfig
    from titaninfra.rl.services.inkling2_mtp import OnlineDraft

    monkeypatch.setenv("RANK", "0")
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    draft = OnlineDraft(DSparkConfig(raw_model_path=str(tmp_path)))

    def update(model, groups, taps, version):
        draft.receipt(version)
        draft.pending = supervised
        return {}

    monkeypatch.setattr(draft, "capture", lambda *args: nullcontext())
    monkeypatch.setattr(draft, "update", update)
    fakes.service._mtp = draft
    fakes.exports = []
    if online:
        def export(actual, version):
            fakes.exports.append(version)
            return {"draft_receipt": actual.receipt(version)}

        fakes.service._draft_binding = SimpleNamespace(export=export, recipe_sha256=draft.identity)
    return fakes


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("supervised", [False, True])
def test_draft_publish_requires_joint_commit(monkeypatch, tmp_path, online, supervised):
    fakes = _draft_service(monkeypatch, tmp_path, online=online, supervised=supervised)
    service = fakes.service
    result = _run(service.train_with_metrics(_admitted_groups(fakes), expected_version=0))
    assert result.policy_version == service._version == fakes.engine.num_completed_steps == 1
    assert result.metrics["mtp/version"] == int(supervised)
    receipt = _run(service.publish_weights(1))
    assert receipt.policy_version == 1
    assert fakes.transfer.send_calls == 1
    assert fakes.exports == ([1] if online else [])
    if online:
        assert receipt.draft_export["draft_receipt"] == service._mtp.receipt(1)
    else:
        assert not hasattr(receipt, "draft_export")


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("partial", [False, True])
def test_failed_draft_commit_blocks_old_and_new_publication(monkeypatch, tmp_path, online, partial):
    fakes = _draft_service(monkeypatch, tmp_path, online=online)
    service = fakes.service
    commit = service._mtp.commit

    def fail_commit(version):
        assert fakes.engine.num_completed_steps == version == 1
        assert service._version == 0
        if partial:
            commit(version)
        raise RuntimeError("draft commit interrupted")

    monkeypatch.setattr(service._mtp, "commit", fail_commit)
    with pytest.raises(RuntimeError, match="draft commit interrupted"):
        _run(service.train(_admitted_groups(fakes), expected_version=0))
    assert service._version == 0
    assert fakes.engine.num_completed_steps == 1
    with pytest.raises(TrainerStateError, match="engine step"):
        _run(service.publish_weights(0))
    with pytest.raises(StaleVersionError):
        _run(service.publish_weights(1))
    assert not fakes.transfer_factory_calls
    assert not fakes.transfer.send_calls
    assert not fakes.exports


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("failure", ["pending", "failed"])
def test_draft_publish_rechecks_committed_state_on_reused_channels(monkeypatch, tmp_path, online, failure):
    fakes = _draft_service(monkeypatch, tmp_path, online=online)
    service = fakes.service
    version = _run(service.train(_admitted_groups(fakes), expected_version=0))
    _run(service.publish_weights(version))
    setattr(service._mtp, failure, True)
    with pytest.raises(RuntimeError, match="committed state"):
        _run(service.publish_weights(version))
    assert fakes.transfer.send_calls == 1
    assert fakes.exports == ([1] if online else [])


def test_online_draft_publish_checks_controller_binding_before_target_send(monkeypatch, tmp_path):
    fakes = _draft_service(monkeypatch, tmp_path, online=True)
    version = _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    fakes.service._draft_binding.recipe_sha256 = "0" * 64
    with pytest.raises(TrainerStateError, match="recipe differs from the controller"):
        _run(fakes.service.publish_weights(version))
    assert not fakes.transfer_factory_calls
    assert not fakes.transfer.send_calls
    assert not fakes.exports


@pytest.mark.parametrize("failure", ["stale", "remote", "mismatch"])
def test_draft_publish_agrees_before_any_rank_sends(monkeypatch, tmp_path, failure):
    fakes = _draft_service(monkeypatch, tmp_path, online=False)
    service = fakes.service
    version = _run(service.train(_admitted_groups(fakes), expected_version=0))
    receipt = service._mtp.receipt(version)
    if failure == "stale":
        service._version = 0

    def gather(rows, local):
        rows[0] = local
        peer = dict(receipt, draft_version=0) if failure == "mismatch" else receipt
        rows[1] = ((version, peer), "uncommitted draft" if failure == "remote" else None)

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    reason = {"stale": "rank 0: StaleVersionError", "remote": "rank 1: uncommitted draft", "mismatch": "disagree"}
    with pytest.raises(TrainerStateError, match=reason[failure]):
        _run(service.publish_weights(version))
    assert not fakes.transfer_factory_calls
    assert not fakes.transfer.send_calls


def test_publish_failure_propagates_without_committing(monkeypatch, tmp_path):
    boom = RuntimeError("nccl rendezvous timeout")
    fakes = _make_service(monkeypatch, tmp_path, num_completed_steps=0, transfer_fail=boom)
    _initialize(fakes)
    service, engine = fakes.service, fakes.engine

    version = _run(service.train(_admitted_groups(fakes), expected_version=0))
    with pytest.raises(RuntimeError) as exc_info:
        _run(service.publish_weights(version))
    assert exc_info.value is boom

    # Nothing committed: engine version unchanged, retry allowed, no latching.
    assert engine.num_completed_steps == version
    fakes.transfer.fail = None
    receipt = _run(service.publish_weights(version))
    assert receipt.policy_version == version
    assert fakes.transfer.send_calls == 2


# ---------------------------------------------------------------------------
# publish receipt: bounded ULP monitoring evidence
# ---------------------------------------------------------------------------


class _TinyHFAdapter:
    """Real-source adapter over the tiny three-tensor fake model (matches the
    ``model.safetensors.index.json`` universe ``_make_service`` writes)."""

    def to_hf(self, state_dict, *, to_quantized_layout=False):
        out = {}
        for key, value in state_dict.items():
            if key == "block0.weight":
                out["language_model.block.0.weight"] = value
            elif key == "block1.weight":
                out["language_model.block.1.weight"] = value
            elif key == "vision.weight":
                out["vision_tower.blocks.0.weight"] = value
            else:
                raise ValueError(f"unmapped titan key {key!r}")
        return out


def _real_source_service(monkeypatch, tmp_path, **service_kwargs):
    """``_make_service`` with the REAL :class:`KimiHFWeightSource` over a tiny
    fp32 model, so publish receipts carry genuinely computed ULP metrics."""
    from titaninfra.rl.weights.hf_source import KimiHFWeightSource

    fakes = _make_service(monkeypatch, tmp_path, **service_kwargs)
    fakes.engine.state_dict_adapter = _TinyHFAdapter()
    fakes.engine.model_parts = [
        _FakeModelPart(
            {
                "block0.weight": torch.arange(8, dtype=torch.float32) / 100.0,
                "block1.weight": torch.arange(8, dtype=torch.float32) / 50.0,
                "vision.weight": torch.zeros(4, 12),
            }
        )
    ]
    monkeypatch.setattr(_service_module(), "KimiHFWeightSource", KimiHFWeightSource)
    return fakes


def test_sparse_two_replicas(monkeypatch, tmp_path):
    from unittest.mock import Mock

    class NativePatch(SimpleNamespace):
        pass

    monkeypatch.setitem(
        sys.modules, 'vllm.distributed.weight_transfer.sparse_nccl_engine',
        SimpleNamespace(SparseWeightPatch=NativePatch),
    )
    config = _two_generator_config(weights=VLLMWeightConfig(backend="sparse_nccl"))
    generators = [
        config.generator_for_replica(i).model_copy(update={"base_url": f"http://localhost:{8000 + i}"})
        for i in range(2)
    ]
    fakes = _initialize(_real_source_service(monkeypatch, tmp_path, config=config,
                                             generator_configs=generators))
    service = fakes.service
    clients = [_FakeInnerWeightClient(), _FakeInnerWeightClient()]
    sent = [[], []]
    service._weight_client_factory = lambda g: VLLMWeightSyncClientAdapter(clients[generators.index(g)])

    def factory(*, master_port, **kwargs):
        return SimpleNamespace(send_weight_chunk=sent[master_port - 29500].append)

    service._transfer_factory = factory
    assert _run(service.publish_weights(0)).timings['seed']
    source = service._transfer_source
    spy = Mock(wraps=source.diff)
    monkeypatch.setattr(source, 'diff', spy)
    fakes.engine.model_parts[0]._tensors['block0.weight'][0] = 9
    version = _run(service.train(_admitted_groups(fakes), expected_version=0))
    assert _run(service.publish_weights(version)).timings['changed_bf16_elements'] == 1
    spy.assert_called_once_with()
    assert sent[0] and all(a is b for a, b in zip(*sent, strict=True))
    assert isinstance(sent[0][0][0], NativePatch)
    version = _run(service.train(_admitted_groups(fakes), expected_version=version))
    receipt = _run(service.publish_weights(version))
    assert receipt.timings['changed_bf16_ratio'] == 0
    json.dumps(receipt.timings)
    for client in clients:
        assert client.calls == [event for i in range(3) for event in
                                [('start_update',), ('finish_update', str(i))]]


def test_publish_receipt_attaches_real_ulp_metrics_across_two_versions(monkeypatch, tmp_path):
    """Two real publishes over the real monitored source: the first receipt
    carries the baseline-only manifest, the second carries real deltas, and
    the receipt consumes the one-shot evidence exactly once."""
    fakes = _initialize(_real_source_service(monkeypatch, tmp_path))
    service, engine = fakes.service, fakes.engine

    receipt0 = _run(service.publish_weights(0))  # baseline of the initial weights
    metrics0 = receipt0.ulp_metrics
    source = fakes.transfer_factory_calls[0]["source"]
    assert isinstance(source, KimiHFWeightSource)
    assert metrics0 is not None
    assert metrics0["version"] == 1
    assert metrics0["num_tensors"] == 2
    assert metrics0["sample_size"] == 1024
    assert metrics0["delta"]["reason"] == "first_publish_baseline"
    assert metrics0["lag"]["reason"] is None
    json.dumps(metrics0)  # receipt evidence must be JSON-safe as-is
    # One-shot consume: the receipt took the only copy off the source.
    assert source._ulp._last_metrics is None

    # One optimizer step nudges every fp32 master element; the receipt for
    # the second publish must show real movement evidence.
    engine.model_parts[0]._tensors["block0.weight"].add_(1e-4)
    version = _run(service.train(_admitted_groups(fakes), expected_version=0))
    assert version == 1
    receipt1 = _run(service.publish_weights(version))
    metrics1 = receipt1.ulp_metrics
    assert metrics1["version"] == 2
    record = next(
        tensor for tensor in metrics1["tensors"] if tensor["key"] == "language_model.block.0.weight"
    )
    assert record["delta"]["reason"] is None
    assert record["delta"]["fractions"]["master_changed_fraction"] == 1.0
    json.dumps(metrics1)
    # The original NCCL path is untouched: exactly one send per publish.
    assert fakes.transfer.send_calls == 2


def test_publish_receipt_ulp_metrics_none_for_legacy_source(monkeypatch, tmp_path):
    """Sources without the monitoring seam (legacy fakes) leave the trailing
    receipt field at its default instead of breaking publish."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path, num_completed_steps=0))
    version = _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    receipt = _run(fakes.service.publish_weights(version))
    assert receipt.ulp_metrics is None


@pytest.mark.parametrize("fail_update", [False, True])
def test_publish_nccl_fanout_transaction(monkeypatch, tmp_path, fail_update):
    import sys
    from dataclasses import make_dataclass
    from threading import Event
    from unittest.mock import Mock

    info = make_dataclass("UpdateInfo", ["names", "dtype_names", "shapes"])
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.weight_transfer.nccl_engine",
        SimpleNamespace(NCCLWeightTransferUpdateInfo=info),
    )
    config = _two_generator_config(train=_train(ckpt_subdir=str(tmp_path / "rl-ckpt")))
    generators = [
        config.generator_for_replica(i).model_copy(update={"base_url": f"http://127.0.0.1:{18090 + i}"})
        for i in range(2)
    ]
    fakes = _real_source_service(monkeypatch, tmp_path, config=config, generator_configs=generators)
    service = fakes.service
    clients = [Mock(), Mock()]
    for client in clients:
        client.current_version.return_value = None
        client.finish_update.side_effect = lambda version, receiver=client: setattr(
            receiver.current_version, "return_value", version
        )
    drained = Event()
    error = RuntimeError("receiver failed after gather")

    def fail_after_gather(info):
        assert drained.wait(timeout=10)
        raise error

    if fail_update:
        clients[1].update_weights.side_effect = fail_after_gather

    def checked_iter(source, meta):
        yield from source.iter_full()
        drained.set()

    def transfer_factory(*, source, client, **kwargs):
        return SimpleNamespace(
            source=source,
            client=client,
            is_sender=True,
            packed=False,
            packed_buffer_size_bytes=1024,
            packed_num_buffers=2,
            model_update_group=Mock(),
            _sent_meta=None,
            _checked_iter=checked_iter,
            _post_send_sync=Mock(),
        )

    service._weight_client_factory = lambda gen: VLLMWeightSyncClientAdapter(clients[generators.index(gen)])
    service._transfer_factory = transfer_factory
    _initialize(fakes)
    passes = Mock(wraps=KimiHFWeightSource.iter_full)
    monkeypatch.setattr(KimiHFWeightSource, "iter_full", lambda self: passes(self))
    if fail_update:
        with pytest.raises(RuntimeError) as caught:
            _run(service.publish_weights(0))
        assert caught.value is error
        assert service._transfer_source._ulp._pass_version == 0
        assert service._transfer_source.consume_last_ulp_metrics() is None
        for client in clients:
            client.finish_update.assert_not_called()
            client.current_version.assert_not_called()
    else:
        receipt = _run(service.publish_weights(0))
        assert receipt.ulp_metrics["version"] == 1
        assert receipt.timings["send_weights_s"] >= receipt.timings["fanout_s"] >= 0
        assert not any(key.startswith("per_channel_s.") for key in receipt.timings)
        for client in clients:
            client.finish_update.assert_called_once_with("0")
            client.current_version.assert_called_once_with()
    passes.assert_called_once_with(service._transfer_source)
    assert drained.is_set()


def test_publish_consumes_first_replay_ulp_metrics_after_all_replica_sends(monkeypatch, tmp_path):
    """Two replicas replay the source; receipts retain the first pass of each
    publish so a later same-weight replay cannot erase the real update delta."""
    base_config = _two_generator_config(train=_train(ckpt_subdir=str(tmp_path / "rl-ckpt")))
    generator_configs = [
        base_config.generator_for_replica(index).model_copy(
            update={"base_url": f"http://127.0.0.1:{18090 + index}"}
        )
        for index in range(2)
    ]
    fakes = _real_source_service(
        monkeypatch, tmp_path, config=base_config, generator_configs=generator_configs
    )
    service = fakes.service
    inners = [_FakeInnerWeightClient(), _FakeInnerWeightClient()]
    clients = [VLLMWeightSyncClientAdapter(inner) for inner in inners]
    engines = [_FakeTransferEngine(), _FakeTransferEngine()]
    sources: list[object] = []

    def weight_client_factory(generator_config):
        return clients[generator_configs.index(generator_config)]

    def transfer_factory(*, backend, rank, client, source, generator_config, master_port=None):
        index = generator_configs.index(generator_config)
        engines[index].client = client
        engines[index].source = source
        sources.append(source)
        return engines[index]

    service._weight_client_factory = weight_client_factory
    service._transfer_factory = transfer_factory
    _initialize(fakes)

    version = _run(service.train(_admitted_groups(fakes), expected_version=0))
    receipt = _run(service.publish_weights(version))

    assert sources[0] is sources[1]
    assert [engine.send_calls for engine in engines] == [1, 1]
    metrics = receipt.ulp_metrics
    assert metrics is not None
    # The first unconsumed pass is the publish baseline, not replay #2.
    assert metrics["version"] == 1
    assert metrics["delta"]["reason"] == "first_publish_baseline"
    assert sources[0]._ulp._last_metrics is None  # exactly one consume

    # Model a real optimizer update before the next publish; otherwise
    # no_master_change is correct rather than useful multi-replay evidence.
    fakes.engine.model_parts[0]._tensors["block0.weight"].add_(1e-4)
    version2 = _run(service.train(_admitted_groups(fakes), expected_version=version))
    receipt2 = _run(service.publish_weights(version2))
    assert [engine.send_calls for engine in engines] == [2, 2]
    for result in (receipt, receipt2):
        timings = result.timings
        assert timings["build_source_s"] >= 0
        assert timings["ulp_consume_s"] >= 0
        assert timings["send_weights_s"] >= timings["per_channel_s.0"] >= 0
        assert timings["send_weights_s"] >= timings["per_channel_s.1"] >= 0
        json.dumps(timings, allow_nan=False)
    assert receipt2.timings["build_source_s"] == 0
    assert not any(key.startswith("setup/") for key in receipt2.timings)
    assert sources[0]._ulp._pass_version == receipt2.ulp_metrics["version"] == 2
    assert receipt2.ulp_metrics["delta"]["reason"] is None
    assert receipt2.ulp_metrics["delta"]["capture_ratio"] is not None


def test_publish_stages_the_server_label_for_the_bare_engine_finish(monkeypatch, tmp_path):
    """End-to-end through the service with a real adapter over a fake inner:
    vLLM 0.33.1's NCCL engine finishes bare, so the service stages
    ``str(version)`` on the client, the bare finish carries it to the server,
    and a failed round leaves neither receipt nor a stale label."""
    inner = _FakeInnerWeightClient()
    adapter = VLLMWeightSyncClientAdapter(inner)
    boom = RuntimeError("nccl exploded mid-round")
    fakes = _initialize(_make_service(monkeypatch, tmp_path, weight_client=adapter, transfer_fail=boom))
    service = fakes.service

    version = _run(service.train(_admitted_groups(fakes), expected_version=0))
    with pytest.raises(RuntimeError, match="nccl exploded"):
        _run(service.publish_weights(version))
    assert adapter.pending_weight_version == "1"  # staged, never finished
    assert ("finish_update", "1") not in inner.calls

    # The next round stages its own label: the stale one is never forwarded.
    fakes.transfer.fail = None
    version2 = _run(service.train(_admitted_groups(fakes), expected_version=1))
    receipt = _run(service.publish_weights(version2))
    assert receipt.weight_version == "2"
    finishes = [call for call in inner.calls if call[0] == "finish_update"]
    assert finishes == [("finish_update", "2")]  # exactly one finish, fresh label
    assert adapter.pending_weight_version is None


def test_receipt_is_a_frozen_record():
    receipt = WeightPublishReceipt(
        policy_version=1,
        weight_version="1",
        backend="nccl",
        num_parameters=3,
        sender_rank=0,
        timings={"send_weights_s": 0.1},
    )
    assert dataclasses.is_dataclass(receipt)
    with pytest.raises(dataclasses.FrozenInstanceError):
        receipt.policy_version = 99  # type: ignore[misc]
    assert StaleVersionError is not None and issubclass(StaleVersionError, RuntimeError)
    assert issubclass(TrainerStateError, RuntimeError)


# ---------------------------------------------------------------------------
# Weight sync client adapter: bridges titaninfra names onto the official protocol
# ---------------------------------------------------------------------------


def test_weight_sync_client_adapter_maps_official_protocol_names():
    inner = _FakeInnerWeightClient()
    adapter = VLLMWeightSyncClientAdapter(inner)

    adapter.init_weight_transfer_engine({"backend": "nccl"})
    adapter.start_weight_update()
    adapter.update_weights({"names": ["a"]})
    adapter.finish_weight_update()
    adapter.finish_weight_update("3")

    assert inner.calls == [
        ("init_transfer_engine", {"backend": "nccl"}),
        ("start_update",),
        ("update_weights", {"names": ["a"]}),
        ("finish_update", None),
        ("finish_update", "3"),
    ]


def test_weight_sync_client_adapter_forwards_errors_unchanged():
    inner = _FakeInnerWeightClient()

    def explode(update_info):
        raise ConnectionError("http 500")

    inner.update_weights = explode
    adapter = VLLMWeightSyncClientAdapter(inner)
    with pytest.raises(ConnectionError, match="http 500"):
        adapter.update_weights({"names": []})


def test_adapter_stages_no_arg_finish_with_pending_label_and_consumes_it():
    """vLLM 0.33.1's NCCL engine ends with a bare finish_weight_update(): the
    adapter forwards exactly the staged pending label, consumes it, and never
    lets a stale label leak into the next round. No second finish call."""
    inner = _FakeInnerWeightClient()
    adapter = VLLMWeightSyncClientAdapter(inner)

    adapter.pending_weight_version = "1"
    adapter.finish_weight_update()  # the real no-arg engine behavior
    assert inner.calls[-1] == ("finish_update", "1")
    assert adapter.pending_weight_version is None  # consumed

    adapter.finish_weight_update()  # next round without staging stays unlabeled
    assert inner.calls[-1] == ("finish_update", None)

    adapter.pending_weight_version = "7"
    adapter.finish_weight_update("9")  # an explicit label always wins
    assert inner.calls[-1] == ("finish_update", "9")
    assert adapter.pending_weight_version is None
    finishes = [call for call in inner.calls if call[0] == "finish_update"]
    assert len(finishes) == 3  # never a second finish per round


def test_adapter_failure_leaves_no_stale_label_and_propagates():
    inner = _FakeInnerWeightClient()

    def explode(weight_version=None):
        raise ConnectionError("finish exploded")

    inner.finish_update = explode
    adapter = VLLMWeightSyncClientAdapter(inner)
    adapter.pending_weight_version = "3"
    with pytest.raises(ConnectionError, match="finish exploded"):
        adapter.finish_weight_update()
    assert adapter.pending_weight_version is None  # consumed, not residual

    inner.finish_update = _FakeInnerWeightClient.finish_update.__get__(inner)
    adapter.finish_weight_update()  # a clean retry without staging is unlabeled
    assert inner.calls[-1] == ("finish_update", None)


# ---------------------------------------------------------------------------
# save_checkpoint / resume_state / close
# ---------------------------------------------------------------------------


def test_save_checkpoint_and_resume_state_delegate_to_engine(monkeypatch, tmp_path):
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    service, engine = fakes.service, fakes.engine

    assert _run(service.resume_state())["policy_version"] == 0
    _run(service.train(_admitted_groups(fakes), expected_version=0))
    _run(service.save_checkpoint(_barrier_state(1, 2, 1), optimizer_updated=True))
    assert engine.calls[-1] == ("save_checkpoint", False)


# ---------------------------------------------------------------------------
# Committed-barrier checkpoint semantics (RED: the redesign moves saving out
# of train() into save_checkpoint(state, *, optimizer_updated=True), which
# owns the committed sidecar next to the upstream step-N checkpoint)
# ---------------------------------------------------------------------------


def _barrier_state(policy_version: int, data_cursor: int, step_serial: int) -> dict:
    """The controller-owned barrier payload handed to save_checkpoint."""
    return {
        "schema_version": 1,
        "state": "committed",
        "policy_version": policy_version,
        "data_cursor": data_cursor,
        "step_serial": step_serial,
        "totals": {"accepted": 4, "excluded": 0, "pending": 0},
    }


def _empty_barrier_after(previous: dict, algorithm) -> dict:
    """Model the SyncController's next fully excluded draw without a policy update."""
    prompts = algorithm.num_prompts_per_step
    totals = dict(previous["totals"])
    totals["excluded"] += prompts * algorithm.group_size
    return dict(
        previous,
        data_cursor=previous["data_cursor"] + prompts,
        step_serial=previous["step_serial"] + 1,
        totals=totals,
    )


def _sidecar_path(ckpt_root: str, step: int) -> Path:
    return Path(ckpt_root) / f"step-{step}" / "rl_state.json"


def _write_sidecar(ckpt_root: str, step: int, payload: dict) -> Path:
    path = _sidecar_path(ckpt_root, step)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _read_sidecar(ckpt_root: str, step: int) -> dict:
    return json.loads(_sidecar_path(ckpt_root, step).read_text(encoding="utf-8"))


def _resumed_service(monkeypatch, tmp_path, *, step: int, sidecar: dict, restored_resume: dict):
    """A service whose fake engine restores from step-N: on-disk committed
    sidecar plus the mirrored value the checkpointer restores."""
    ckpt_root = str(tmp_path / "rl-ckpt")
    _write_sidecar(ckpt_root, step, sidecar)
    return _make_service(
        monkeypatch,
        tmp_path,
        num_completed_steps=step,
        restored_resume=restored_resume,
    )


def test_train_does_not_checkpoint_inside_the_step(monkeypatch, tmp_path):
    """train() = forward/backward + optim_step + version advance only. The
    committed sidecar appears solely when the controller transaction completes
    and the owner calls save_checkpoint — never as a side effect of the step."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path))

    version = _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))

    assert version == 1
    assert not any(c[0] == "save_checkpoint" for c in fakes.engine.calls)
    assert not list(Path(fakes.ckpt_root).rglob("rl_state.json"))


def test_half_update_after_train_leaves_no_committed_sidecar(monkeypatch, tmp_path):
    """Controller view of the half-update: train() produced a new version but
    the transaction died before save_checkpoint. Resume must not see v1 as
    committed — no engine save happened and no sidecar exists."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    # The publish/verify leg fails here in the real transaction; nothing saves.

    assert not any(c[0] == "save_checkpoint" for c in fakes.engine.calls)
    assert not list(Path(fakes.ckpt_root).rglob("rl_state.json"))


def test_save_checkpoint_committed_barrier_writes_sidecar_beside_step_checkpoint(
    monkeypatch, tmp_path
):
    """optimizer_updated=True: engine.save_checkpoint first (the real step-N
    directory appears), then the sidecar lands atomically inside it — temp
    file + os.replace, no residue."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))  # v1, unsaved
    state = _barrier_state(policy_version=1, data_cursor=2, step_serial=1)

    _run(fakes.service.save_checkpoint(state, optimizer_updated=True))

    assert ("save_checkpoint", False) in fakes.engine.calls
    step_dir = Path(fakes.ckpt_root) / "step-1"
    assert sorted(p.name for p in step_dir.iterdir()) == ["rl_state.json"]
    sidecar = _read_sidecar(fakes.ckpt_root, 1)
    for key, value in state.items():
        assert sidecar[key] == value
    assert sidecar["schema_version"] == 1


def test_save_checkpoint_writes_joint_state_into_mirrored_resume_before_engine_save(
    monkeypatch, tmp_path
):
    """The barrier payload is persisted WITH the model checkpoint: the fake
    snapshots the mirrored value at engine-save time and must see the joint
    state, not a bare version number."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    state = _barrier_state(policy_version=1, data_cursor=2, step_serial=1)

    _run(fakes.service.save_checkpoint(state, optimizer_updated=True))

    assert fakes.engine.saved_resume_values[-1] == state


def test_save_checkpoint_empty_step_updates_sidecar_without_rewriting_model(
    monkeypatch, tmp_path
):
    """optimizer_updated=False with N>0: an empty (vacuous) step advances the
    joint state but must not rewrite the model checkpoint."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    _run(fakes.service.save_checkpoint(_barrier_state(1, 2, 1), optimizer_updated=True))
    saves_before = [c for c in fakes.engine.calls if c[0] == "save_checkpoint"]

    invalid = _barrier_state(1, 4, 2)
    before = _read_sidecar(fakes.ckpt_root, 1)
    with pytest.raises(TrainerStateError, match="synchronous checkpoint cursor"):
        _run(fakes.service.save_checkpoint(invalid, optimizer_updated=False))
    assert _read_sidecar(fakes.ckpt_root, 1) == before
    assert _run(fakes.service.resume_state()) == before
    valid = dict(invalid, totals={"accepted": 4, "excluded": 4, "pending": 0})
    _run(fakes.service.save_checkpoint(valid, optimizer_updated=False))

    saves_after = [c for c in fakes.engine.calls if c[0] == "save_checkpoint"]
    assert saves_after == saves_before  # the model was not rewritten
    sidecar = _read_sidecar(fakes.ckpt_root, 1)
    assert sidecar["policy_version"] == 1
    assert sidecar["data_cursor"] == 4
    assert sidecar["step_serial"] == 2
    assert sidecar["schema_version"] == 1


def test_save_checkpoint_engine_failure_writes_no_sidecar_and_propagates(monkeypatch, tmp_path):
    """A failed engine save must not produce a sidecar — no fake commit."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    boom = RuntimeError("disk full during dcp save")
    fakes.engine.fail_save = boom

    with pytest.raises(RuntimeError) as exc_info:
        _run(
            fakes.service.save_checkpoint(
                _barrier_state(1, 2, 1), optimizer_updated=True
            )
        )
    assert exc_info.value is boom
    assert not list(Path(fakes.ckpt_root).rglob("rl_state.json"))


def test_save_checkpoint_writes_sidecar_only_on_rank0(monkeypatch, tmp_path):
    """Every trainer rank joins the engine save (the DCP collective), but only
    rank 0 writes the committed sidecar."""
    monkeypatch.setenv("RANK", "1")
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))

    _run(fakes.service.save_checkpoint(_barrier_state(1, 2, 1), optimizer_updated=True))

    assert ("save_checkpoint", False) in fakes.engine.calls
    assert not list(Path(fakes.ckpt_root).rglob("rl_state.json"))


def test_initialize_restores_joint_state_from_committed_sidecar(monkeypatch, tmp_path):
    """Resume at step-N reads step-N/rl_state.json and exposes it via
    resume_state(); the mirrored restored version and the sidecar agree."""
    sidecar = {
        "state": "committed",
        "policy_version": 2,
        "data_cursor": 4,
        "step_serial": 2,
        "totals": {"accepted": 8, "excluded": 0, "pending": 0},
        "schema_version": 1,
    }
    # A version-only artificial mirror cannot prove the committed cursor.
    fakes = _resumed_service(
        monkeypatch,
        tmp_path,
        step=2,
        sidecar=sidecar,
        restored_resume={"policy_version": 2},
    )
    with pytest.raises(TrainerStateError, match="invalid synchronous checkpoint mirror"):
        _initialize(fakes)
    fakes = _resumed_service(monkeypatch, tmp_path, step=2, sidecar=sidecar, restored_resume=sidecar)
    _initialize(fakes)

    resumed = _run(fakes.service.resume_state())
    assert resumed["state"] == "committed"
    assert resumed["policy_version"] == 2
    assert resumed["data_cursor"] == 4
    assert resumed["step_serial"] == 2
    assert resumed["totals"] == {"accepted": 8, "excluded": 0, "pending": 0}
    assert resumed["schema_version"] == 1


def test_initialize_fails_loud_when_committed_sidecar_is_missing(monkeypatch, tmp_path):
    """A candidate checkpoint without its committed sidecar must not be treated
    as a committed barrier — refuse instead of resuming into ambiguity."""
    fakes = _make_service(
        monkeypatch,
        tmp_path,
        num_completed_steps=2,
        restored_resume={"policy_version": 2},
    )

    with pytest.raises(TrainerStateError, match="rl_state"):
        _run(fakes.service.initialize())


def test_initialize_fails_loud_when_sidecar_conflicts_with_restored_version(
    monkeypatch, tmp_path
):
    """Sidecar and mirrored state disagree about the committed version: the
    checkpoint is internally inconsistent — fail loudly."""
    fakes = _resumed_service(
        monkeypatch,
        tmp_path,
        step=2,
        sidecar=_barrier_state(policy_version=1, data_cursor=2, step_serial=1),
        restored_resume={"policy_version": 2},
    )

    with pytest.raises(TrainerStateError, match="policy_version"):
        _run(fakes.service.initialize())


def test_rl_cannot_load_a_cursor_without_the_completed_step():
    with pytest.raises(ValueError, match=r"train_state.*train\.exclude_from_loading"):
        _config(train=_train().model_dump(exclude_unset=True) | {"exclude_from_loading": ["train_state"]})


@pytest.mark.parametrize("filtered", [False, True])
def test_step_zero_cannot_discard_a_restored_cursor(monkeypatch, tmp_path, filtered):
    mirrored = _barrier_state(1, 2, 1)
    if filtered:
        mirrored["prompt_filter"] = {"selected_ids": ["first", "fourth"]}
    fakes = _make_service(monkeypatch, tmp_path, num_completed_steps=0, restored_resume=mirrored)
    with pytest.raises(TrainerStateError, match="prompt_filter" if filtered else "step 0"):
        _initialize(fakes)


def test_initialize_fresh_run_returns_zero_joint_state(monkeypatch, tmp_path):
    """A fresh run (engine at step 0, no sidecar) exposes the zero joint
    state instead of restored garbage."""
    fakes = _initialize(_make_service(monkeypatch, tmp_path))

    resumed = _run(fakes.service.resume_state())
    assert resumed["state"] == "committed"
    assert resumed["policy_version"] == 0
    assert resumed["data_cursor"] == 0
    assert resumed["step_serial"] == 0
    assert resumed["totals"] == {"accepted": 0, "excluded": 0, "pending": 0}
    assert resumed["schema_version"] == 1


def test_close_is_idempotent_and_never_tears_down_the_process_group(monkeypatch, tmp_path, caplog):
    destroyed: list[tuple] = []

    def _record_destroy(*args, **kwargs):
        destroyed.append((args, kwargs))

    monkeypatch.setattr("torch.distributed.destroy_process_group", _record_destroy)
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    service, engine, transfer = fakes.service, fakes.engine, fakes.transfer

    _run(service.train(_admitted_groups(fakes), expected_version=0))
    _run(service.publish_weights(1))

    service._mtp = object()
    assert service._transfer_source is not None
    with caplog.at_level("INFO"):
        _run(service.close())
        _run(service.close())  # idempotent: a second close is a no-op
    assert service._engine is None and service._mtp is None and service._transfer_source is None
    assert service._logprob_observer is None and service._batcher is None
    assert caplog.text.count("RL trainer service close timing") == 1
    assert "transfer_s=" in caplog.text and "engine_s=" in caplog.text and "release_s=" in caplog.text
    assert engine.closed == 1
    assert transfer.shutdown_calls == 1
    assert destroyed == []

    with pytest.raises(TrainerStateError):
        _run(service.train(_admitted_groups(fakes), expected_version=1))


@pytest.mark.parametrize("cancel_save", [False, True])
def test_close_waits_for_checkpoint_worker_before_closing_engine(monkeypatch, tmp_path, cancel_save):
    """A DCP worker must finish before service teardown, including cancellation."""
    from threading import Event

    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    service, engine = fakes.service, fakes.engine
    _run(service.train(_admitted_groups(fakes), expected_version=0))

    started = Event()
    release = Event()
    order: list[str] = []
    save_checkpoint = engine.save_checkpoint
    close_engine = engine.close

    def blocking_save(*, last_step=False):
        order.append("save_started")
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError("test did not release the fake DCP writer")
        result = save_checkpoint(last_step=last_step)
        order.append("save_returned")
        return result

    def record_close():
        order.append("engine_close")
        close_engine()

    engine.save_checkpoint = blocking_save
    engine.close = record_close

    async def overlap_save_and_close():
        save_task = asyncio.create_task(
            service.save_checkpoint(_barrier_state(1, 2, 1), force=True)
        )
        assert await asyncio.to_thread(started.wait, 3)
        close_task = asyncio.create_task(service.close())
        await asyncio.sleep(0.05)
        assert not close_task.done()
        assert engine.closed == 0

        if cancel_save:
            save_task.cancel()
            await asyncio.sleep(0.05)
            assert not save_task.done()
            assert not close_task.done()

        release.set()
        if cancel_save:
            with pytest.raises(asyncio.CancelledError):
                await save_task
        else:
            await save_task
        await close_task

    _run(overlap_save_and_close())
    assert order == ["save_started", "save_returned", "engine_close"]
    assert engine.closed == 1


def test_close_before_initialize_is_a_safe_no_op(monkeypatch, tmp_path):
    fakes = _make_service(monkeypatch, tmp_path)
    assert _run(fakes.service.close()) is None
    assert fakes.engine.calls == []


# ---------------------------------------------------------------------------
# release_unused_memory(): real per-rank CUDA counters around empty_cache
# ---------------------------------------------------------------------------


def _release_stats(
    *,
    allocated_before: int = 70,
    reserved_before: int = 74,
    allocated_after: int = 70,
    reserved_after: int = 60,
    released_reserved: int = 14,
) -> dict:
    """Canned per-rank manifest in the shape the service reports."""
    return {
        "allocated_before": allocated_before,
        "reserved_before": reserved_before,
        "allocated_after": allocated_after,
        "reserved_after": reserved_after,
        "released_reserved": released_reserved,
    }


def test_release_unused_memory_reports_before_after_and_released_counts(monkeypatch, tmp_path):
    """The service surfaces this rank's real before/after counters verbatim.
    The synchronous helper is the narrow test seam (monkeypatched per test,
    never module-global state)."""
    calls: list[str] = []

    def fake_release():
        calls.append("release")
        return _release_stats()

    module = _service_module()
    monkeypatch.setattr(module, "_release_unused_cuda_memory", fake_release)
    fakes = _initialize(_make_service(monkeypatch, tmp_path))

    result = _run(fakes.service.release_unused_memory())

    assert result == _release_stats()
    assert calls == ["release"]  # exactly one release per call


def test_release_unused_memory_requires_initialized_and_not_closed(monkeypatch, tmp_path):
    fakes = _make_service(monkeypatch, tmp_path)

    with pytest.raises(TrainerStateError):
        _run(fakes.service.release_unused_memory())

    _initialize(fakes)
    _run(fakes.service.close())
    with pytest.raises(TrainerStateError):
        _run(fakes.service.release_unused_memory())


def test_release_unused_cuda_memory_helper_reads_real_torch_counters(monkeypatch):
    """The un-faked helper reads torch.cuda counters around empty_cache. On a
    CUDA-less host torch truthfully reports zero; a CUDA host supplies the same
    explicit LOCAL_RANK mapping as the real actor launcher."""
    monkeypatch.setenv("LOCAL_RANK", "0")
    stats = _service_module()._release_unused_cuda_memory()

    assert list(stats) == [
        "allocated_before",
        "reserved_before",
        "allocated_after",
        "reserved_after",
        "released_reserved",
    ]
    assert all(isinstance(value, int) and not isinstance(value, bool) for value in stats.values())
    assert stats["released_reserved"] == stats["reserved_before"] - stats["reserved_after"]
    if not torch.cuda.is_available():
        assert all(value == 0 for value in stats.values())


def test_release_unused_cuda_memory_targets_the_local_rank_device(monkeypatch):
    from contextlib import nullcontext

    module = _service_module()
    monkeypatch.setattr(module, "_get_local_device", lambda: "cuda:1", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    entered = []
    reads = []

    def device_context(device):
        entered.append(device)
        return nullcontext()

    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(
        torch.cuda,
        "memory_allocated",
        lambda device=None: reads.append(("allocated", device)) or 0,
    )
    monkeypatch.setattr(
        torch.cuda,
        "memory_reserved",
        lambda device=None: reads.append(("reserved", device)) or 0,
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    module._release_unused_cuda_memory()

    assert entered == ["cuda:1"]
    assert reads == [
        ("allocated", "cuda:1"),
        ("reserved", "cuda:1"),
        ("allocated", "cuda:1"),
        ("reserved", "cuda:1"),
    ]


def test_release_unused_memory_logs_the_release(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(_service_module(), "_release_unused_cuda_memory", _release_stats)
    fakes = _initialize(_make_service(monkeypatch, tmp_path))

    with caplog.at_level(logging.INFO, logger="titaninfra.rl.services.trainer"):
        _run(fakes.service.release_unused_memory())

    messages = [record.getMessage() for record in caplog.records]
    assert any("released unused CUDA memory" in message for message in messages)


# ---------------------------------------------------------------------------
# Logprob ULP diagnostics: observer wiring, pre-optim drain, passthrough
# ---------------------------------------------------------------------------


class _FakeULPInnerLoss:
    """Engine-side loss_fn stand-in for the diagnostics integration tests.

    Mirrors the upstream loss surface the observer relies on: a
    ``global_vocab_size`` attribute and a ``(pred, labels, **loss_kwargs)``
    call contract returning the step loss and metrics.
    """

    def __init__(self, global_vocab_size: int = 17):
        self.global_vocab_size = global_vocab_size
        self.calls: list[tuple] = []

    def __call__(self, pred, labels, **loss_kwargs):
        self.calls.append((pred, labels, loss_kwargs))
        return torch.tensor(1.0), {"loss/mean": torch.tensor(0.5)}


def _ulp_config(tmp_path, **diagnostic_updates):
    config = _config(train=_train(ckpt_subdir=str(tmp_path / "rl-ckpt")))
    if diagnostic_updates:
        config = config.model_copy(
            update={"train": {"logging": {"rl": diagnostic_updates}}}
        )
    return config


def _ulp_payloads(tokens_per_group: int = 5) -> list[dict]:
    """One pred/labels/loss_kwargs leaf payload per admitted group (2 groups)."""
    vocab = 17
    payloads = []
    for group in range(_NUM_PROMPTS):
        generator = torch.Generator().manual_seed(100 + group)
        pred = torch.randn(tokens_per_group, vocab, generator=generator)
        labels = torch.randint(0, vocab, (tokens_per_group,), generator=generator)
        behavior = -torch.nn.functional.cross_entropy(pred, labels, reduction="none")
        if group == 1:
            behavior[0] = float("nan")  # non-finite behavior drops out
        payloads.append(
            {
                "pred": pred,
                "labels": labels,
                "loss_kwargs": {
                    "generator_logprobs": behavior,
                    "temperature": torch.ones(tokens_per_group),
                    "advantages": torch.ones(tokens_per_group),
                    "loss_mask": torch.ones(tokens_per_group, dtype=torch.bool),
                },
            }
        )
    return payloads


def test_logprob_ulp_disabled_keeps_the_original_path_verbatim(monkeypatch, tmp_path):
    """Default diagnostics: no wrapper is installed, engine.loss_fn stays the
    object the engine factory produced, and the step manifest carries no
    diagnostics key and pays no observer overhead."""
    inner = _FakeULPInnerLoss()
    fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            config=_ulp_config(tmp_path),
            engine_loss_fn=inner,
            microbatch_payloads=_ulp_payloads(),
        )
    )
    engine = fakes.engine
    assert engine.loss_fn is inner

    result = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    assert result.policy_version == 1
    assert "diagnostics/logprob_ulp" not in result.metrics
    # The engine's own loss is driven directly (one call per microbatch
    # leaf): no wrapper was interposed, nothing was drained.
    assert engine.loss_fn is inner
    assert engine.loss_fn_calls == 2
    assert engine.drains_at_optim == [None]


def test_initialize_wraps_engine_loss_fn_when_logprob_ulp_enabled(monkeypatch, tmp_path):
    from titaninfra.rl.diagnostics.loss_observer import LogprobULPObserver

    inner = _FakeULPInnerLoss()
    fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            config=_ulp_config(tmp_path, logprob_ulp=True),
            engine_loss_fn=inner,
            microbatch_payloads=_ulp_payloads(),
        )
    )
    engine, service = fakes.engine, fakes.service

    assert isinstance(engine.loss_fn, LogprobULPObserver)
    assert engine.loss_fn.inner is inner  # compositional wrap, inner untouched
    assert service._logprob_observer is engine.loss_fn
    # Wrapping replaces the instance attribute AFTER engine.initialize, like
    # the eager _forward_backward_body contract requires.
    kinds = [c[0] for c in engine.calls]
    _assert_ordered_subsequence(kinds, ["initialize", "load_checkpoint"])


def test_initialize_wraps_inner_loss_when_chunked_logits_are_enabled(monkeypatch, tmp_path):
    from titaninfra.rl.diagnostics.loss_observer import LogprobULPObserver

    config = _ulp_config(tmp_path, logprob_ulp=True)
    config = config.model_copy(
        update={
            "algorithm": config.algorithm.model_copy(
                update={"num_loss_chunks": 8}
            )
        }
    )
    inner = _FakeULPInnerLoss()
    outer = SimpleNamespace(loss_fn=inner)
    fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            config=config,
            engine_loss_fn=outer,
        )
    )

    assert fakes.engine.loss_fn is outer
    assert isinstance(outer.loss_fn, LogprobULPObserver)
    assert outer.loss_fn.inner is inner


def test_train_with_metrics_drains_logprob_ulp_before_the_optimizer_commits(monkeypatch, tmp_path):
    """The real TrainStepResult carries the full-step manifest; the drain ran
    after forward_backward and before optim_step, and the non-finite behavior
    token was excluded by the effective mask."""
    fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            config=_ulp_config(tmp_path, logprob_ulp=True),
            engine_loss_fn=_FakeULPInnerLoss(),
            microbatch_payloads=_ulp_payloads(),
        )
    )
    engine, service = fakes.engine, fakes.service

    result = _run(service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    assert result.policy_version == 1
    manifest = result.metrics["diagnostics/logprob_ulp"]
    # 2 groups x 5 tokens - 1 non-finite behavior = 9 compared tokens; the
    # behavior was the exact cross-entropy recompute, so all 9 are exact.
    assert manifest["count"] == 9
    assert manifest["exact_fraction"] == 1.0
    json.dumps(result.metrics)
    # The engine really drove the wrapped loss once per microbatch, and the
    # drain happened BEFORE the optimizer committed (one drain recorded).
    assert engine.loss_fn_calls == 2
    assert engine.drains_at_optim == [1]
    assert service._logprob_observer.num_observations == 0  # drained, not leaked


def test_worker_numerics_record_separates_training_and_export_versions(monkeypatch, tmp_path):
    fakes = _initialize(
        _real_source_service(
            monkeypatch, tmp_path, config=_ulp_config(tmp_path, logprob_ulp=True),
            engine_loss_fn=_FakeULPInnerLoss(), microbatch_payloads=_ulp_payloads(),
        )
    )
    service = fakes.service
    path = _record_worker_startup(service, fakes.engine, tmp_path)
    _run(service.publish_weights(0))
    state = service.monitoring_output.state
    assert state["trainer_numerics"] == {"export": {"policy_version": 0, "owner_dtypes": ["bfloat16"]}}
    _run(service.train_with_metrics(_admitted_groups(fakes), expected_version=0))
    _run(service.publish_weights(1))
    # No extra flush in the training or publication hot path.
    assert not path.exists()
    service.monitoring_output.persist()
    record = json.loads(path.read_bytes())["trainer_numerics"]
    assert record["export"] == {"policy_version": 1, "owner_dtypes": ["bfloat16"]}
    assert record["loss"] == {
        "trainer_version": 0,
        "dtypes": {
            "logits": ["float32"], "temperature": ["float32"],
            "generator_logprobs": ["float32"], "trainer_logprobs": ["float32"],
        },
    }


def test_logprob_ulp_failed_step_observations_do_not_leak_into_retry(monkeypatch, tmp_path):
    fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            config=_ulp_config(tmp_path, logprob_ulp=True),
            engine_loss_fn=_FakeULPInnerLoss(),
            microbatch_payloads=_ulp_payloads(),
        )
    )
    engine, service = fakes.engine, fakes.service
    forward_backward = engine.forward_backward

    def fail_after_loss(**kwargs):
        forward_backward(**kwargs)
        raise RuntimeError("forward failed after producing loss observations")

    engine.forward_backward = fail_after_loss
    with pytest.raises(RuntimeError, match="after producing"):
        _run(service.train_with_metrics(_admitted_groups(fakes), expected_version=0))
    assert service._logprob_observer.num_observations == 2
    assert engine.num_completed_steps == 0

    engine.forward_backward = forward_backward
    result = _run(service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    assert result.metrics["diagnostics/logprob_ulp"]["count"] == 9
    assert service._logprob_observer.num_observations == 0


def test_logprob_ulp_missing_observation_fails_loud_without_advancing(monkeypatch, tmp_path):
    """No observation stashed (the engine never invoked the wrapped loss) must
    drain loud: the error propagates before optim_step, the version stays,
    and the batch is released."""
    fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            config=_ulp_config(tmp_path, logprob_ulp=True),
            engine_loss_fn=_FakeULPInnerLoss(),  # engine never calls it: pred is None
            microbatch_payloads=[
                {"loss_kwargs": payload["loss_kwargs"]} for payload in _ulp_payloads()
            ],
        )
    )
    service, engine, batcher = fakes.service, fakes.engine, fakes.batcher

    with pytest.raises(RuntimeError, match="no observation"):
        _run(service.train_with_metrics(_admitted_groups(fakes), expected_version=0))

    assert engine.num_completed_steps == 0
    assert [c[0] for c in engine.calls].count("optim_step") == 0
    assert batcher.released == 1
    with pytest.raises(StaleVersionError):
        _run(service.train(_admitted_groups(fakes), expected_version=1))


def test_logprob_ulp_rejects_pp_engines_loudly(monkeypatch, tmp_path):
    """P2 is non-PP: with pipeline parallelism the schedule binds the loss at
    initialize and would replay a stale observation, so enabling the
    diagnostics on a pp>1 engine fails at initialize time."""
    fakes = _make_service(
        monkeypatch,
        tmp_path,
        config=_ulp_config(tmp_path, logprob_ulp=True),
        engine_loss_fn=_FakeULPInnerLoss(),
        engine_pp=2,
    )

    with pytest.raises(TrainerStateError, match="pp"):
        _run(fakes.service.initialize())
    assert fakes.engine.loss_fn_calls == 0


def test_logprob_ulp_requires_a_loss_fn_on_the_engine(monkeypatch, tmp_path):
    fakes = _make_service(
        monkeypatch,
        tmp_path,
        config=_ulp_config(tmp_path, logprob_ulp=True),
        engine_loss_fn=None,
    )

    with pytest.raises(TrainerStateError, match="loss_fn"):
        _run(fakes.service.initialize())


def test_build_weight_source_passes_through_the_configured_ulp_sample_size(monkeypatch, tmp_path):
    """train.logging.rl.weight_ulp_sample_size (default 1024) reaches
    KimiHFWeightSource verbatim."""
    default_fakes = _initialize(
        _make_service(monkeypatch, tmp_path, config=_ulp_config(tmp_path))
    )
    _run(default_fakes.service.publish_weights(0))
    assert default_fakes.transfer_factory_calls[0]["source"].kwargs["ulp_sample_size"] == 1024

    sized_fakes = _initialize(
        _make_service(
            monkeypatch,
            tmp_path,
            config=_ulp_config(tmp_path, weight_ulp_sample_size=64),
        )
    )
    _run(sized_fakes.service.publish_weights(0))
    assert sized_fakes.transfer_factory_calls[0]["source"].kwargs["ulp_sample_size"] == 64


def test_default_loss_config_wraps_grpo_in_upstream_chunked_loss():
    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.rl.trainer.losses.grpo import GRPOLoss

    from titaninfra.rl.services.trainer import _default_loss_config

    algorithm = _config().algorithm
    plain = _default_loss_config(algorithm, global_vocab_size=163840)
    assert isinstance(plain, GRPOLoss.Config)

    chunked = _default_loss_config(
        algorithm.model_copy(update={"num_loss_chunks": 8}),
        global_vocab_size=163840,
    )
    assert isinstance(chunked, ChunkedLossWrapper.Config)
    assert chunked.num_chunks == 8
    assert isinstance(chunked.loss_fn, GRPOLoss.Config)
    assert chunked.loss_fn.global_vocab_size == 163840
    assert chunked.loss_fn.clip_eps == algorithm.clip_epsilon


def test_optimizer_builder_calls_match_the_public_signature():
    """RL and Pretrain callers must agree with the actual helper signature."""
    import inspect

    from titaninfra.engine._pretrain_helpers import _build_optimizer_config

    signature = inspect.signature(_build_optimizer_config)
    parameters = tuple(signature.parameters.values())
    assert tuple(signature.parameters) == (
        "train_config",
        "param_groups",
        "model_config",
        "model_spec",
        "streams",
        "stage",
        "rl_mtp",
        "saved_matrix_layout",
    )
    assert all(parameter.default is inspect.Parameter.empty for parameter in parameters[:2])
    assert all(parameter.default is None for parameter in parameters[2:])
    assert all(parameter.kind is inspect.Parameter.KEYWORD_ONLY for parameter in parameters[4:])

    train_config, param_groups = object(), []
    model_config, model_spec = object(), object()
    signature.bind(train_config, param_groups)
    signature.bind(train_config, param_groups, model_config, model_spec=model_spec)
    signature.bind(train_config, param_groups, model_config, model_spec=model_spec, stage="rl", rl_mtp=None)

    paths = (
        _service_source_path(),
        _service_source_path().parents[2] / "engine" / "_pretrain_helpers.py",
    )
    calls = 0
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "_build_optimizer_config":
                assert len(node.args) == 3, (
                    f"{path}:{node.lineno} does not pass train_config/param_groups/model_config"
                )
                keywords = [keyword.arg for keyword in node.keywords]
                if path == _service_source_path():
                    assert set(keywords) == {"model_spec", "stage", "rl_mtp"}
                    assert ast.unparse(next(kw.value for kw in node.keywords if kw.arg == "rl_mtp")) == "config.mtp"
                    stage = next(kw.value for kw in node.keywords if kw.arg == "stage")
                    assert ast.literal_eval(stage) == "rl"
                else:
                    assert set(keywords) == {"model_spec", "streams", "saved_matrix_layout"}
                calls += 1
    assert calls == 2


@pytest.mark.parametrize("load_only", [False, True])
def test_checkpoint_manager_config_accepts_every_rl_factory_keyword(load_only):
    """Execute the pinned Config constructor with every keyword used by RL."""
    from titaninfra.checkpointing import TitanInfraCheckpointManager

    tree = ast.parse(_service_source_path().read_text(encoding="utf-8"), filename="trainer.py")
    factory = _function_node(tree, "_default_engine_factory")
    values = {
        "folder": "/outputs/rl-checkpoints",
        "load_only": load_only,
        "interval": 1,
        "keep_latest_k": 2,
        "initial_load_path": None,
        "initial_load_in_hf": False,
        "initial_load_model_only": False,
        "load_step": -1,
        "exclude_from_loading": [],
        "async_mode": "disabled",
        "last_save_model_only": False,
        "last_save_in_hf": False,
        "export_dtype": "float32",
        "enable_first_step_checkpoint": False,
        "model_param_checkpoint_type_map": None,
    }
    for node in ast.walk(factory):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "Config" or not isinstance(node.func.value, ast.Name):
            continue
        if node.func.value.id != "TitanInfraCheckpointManager":
            continue
        keywords = [keyword.arg for keyword in node.keywords]
        unknown = [name for name in keywords if name not in values]
        assert not unknown, f"RL factory uses keywords missing from the pinned values map: {unknown}"
        kwargs = {keyword.arg: values.get(keyword.arg) for keyword in node.keywords}
        config = TitanInfraCheckpointManager.Config(**kwargs)
        assert config._owner is TitanInfraCheckpointManager
        assert config.load_only is load_only
        return
    raise AssertionError("TitanInfraCheckpointManager.Config call not found in the RL engine factory")


def test_engine_factory_disables_accelerator_graphs_for_diagnostics_chunked_loss_and_replay():
    """ULP, per-chunk backward and replay consumption all require eager execution."""
    tree = ast.parse(_service_source_path().read_text(encoding="utf-8"), filename="trainer.py")
    factory = _function_node(tree, "_default_engine_factory")
    call, = [
        node for node in ast.walk(factory)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "_resolve_training_execution"
    ]
    assert [ast.unparse(arg) for arg in call.args] == ["model_config", "train_config", "model_spec"]
    assert {kw.arg: ast.unparse(kw.value) for kw in call.keywords} == {"rl": "config"}
    controls = {
        "disable_accelerator_graphs", "accelerator_graph_per_microbatch_group", "preprocess_microbatch_groups_lazily"
    }
    actual = {kw.arg: ast.unparse(kw.value) for kw in ast.walk(factory) if isinstance(kw, ast.keyword)}
    assert all(actual[key] == f"execution.{key}" for key in controls)


# ---------------------------------------------------------------------------
# Reserved remote acceptance (never runs on CPU)
# ---------------------------------------------------------------------------

REMOTE_PUBLISH_CASE_ID = "P0-TRAINER-SERVICE-PUBLISH"


@pytest.mark.skip(
    reason=(
        f"{REMOTE_PUBLISH_CASE_ID} is reserved for the real dev node "
        "(4xGPU, 2 trainer ranks EP=2+FSDP, native vLLM 0.35.0 on GPU0). "
        "The CPU suite must not pretend to publish real Kimi weights."
    )
)
def test_real_two_trainer_ranks_publish_remote_case():
    """Remote-only acceptance reservation for RLTrainerService.publish_weights.

    Preconditions (run by the external GPU smoke harness in a later round):
    torchrun with 2 trainer ranks building the upstream ``kimi_k2_7/Kimi-VL-A3B`` spec
    (EP=2, dp_shard=-1) from the pinned HF revision, a real native-vLLM 0.35.0
    server with ``--weight-transfer-config '{"backend":"nccl"}'``, and the HF
    checkpoint on disk.

    Assertions (design doc §7.3/§7.4, plan Task 5):
    * initialize() loads the real HF weights as policy 0 on both ranks;
    * one train() performs exactly one optimizer step and save_checkpoint;
    * both trainer ranks enter the same dense ``send_weights_fanout``
      round and traverse the same full-tensor collectives in order.
      Only rank 0 sends and finishes the native NCCL update. Both
      receipts must show ``weight_version="1"`` and follow successful
      server finish, version readback and agreement across ranks.
    * the server /weight_checker compare plus a fixed-prompt logprob probe
      confirm the weights actually switched (v0 vs v1 fixed-output diff).
    """
    raise AssertionError("reserved remote case must be implemented and run on the node")


@pytest.mark.parametrize('lineage', [None, {}, {'run_id': '../bad', 'attempt': 1},
                                    {'run_id': 'ok', 'attempt': True},
                                    {'run_id': 'ok', 'attempt': 0},
                                    {'run_id': 'ok', 'attempt': 1, 'wandb_run_id': ''}])
def test_committed_state_rejects_malformed_optional_logging_lineage(lineage):
    from titaninfra.rl.services.trainer import _validate_joint_state_shape

    state = _barrier_state(1, 2, 1)
    state['logging_lineage'] = lineage
    with pytest.raises(ValueError, match='logging_lineage'):
        _validate_joint_state_shape(state)


def test_interval_barrier(monkeypatch, tmp_path):
    from types import SimpleNamespace

    config = _config(train=_train(steps=6, ckpt_interval=4, ckpt_subdir=str(tmp_path / "rl-ckpt")))
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=config))
    service, engine = fakes.service, fakes.engine
    engine.checkpointer = SimpleNamespace(interval=4)
    save = engine.save_checkpoint
    root = Path(fakes.ckpt_root)

    def gated_save(*, last_step):
        assert not last_step
        assert engine.num_completed_steps % engine.checkpointer.interval == 0
        save(last_step=last_step)
        (root / f"step-{engine.num_completed_steps}" / ".metadata").touch()
        return True

    monkeypatch.setattr(engine, "save_checkpoint", gated_save)
    state = _run(service.resume_state())
    for step in range(1, 7):
        engine.num_completed_steps = service._version = step
        state = dict(
            _empty_barrier_after(state, config.algorithm),
            policy_version=step,
            totals={
                "accepted": state["totals"]["accepted"] + 4,
                "excluded": state["totals"]["excluded"],
                "pending": 0,
            },
        )
        saved = _run(service.save_checkpoint(state, force=step == 6))
        assert saved is (step in (4, 6))
        assert engine.checkpointer.interval == 4
        if step in (4, 5):
            state = _empty_barrier_after(state, config.algorithm)
            assert _run(service.save_checkpoint(state, optimizer_updated=False)) is (step == 4)
            assert service._joint_state == state
        if not saved:
            assert not (root / f"step-{step}").exists()
    assert _read_sidecar(root, 4)["data_cursor"] == 10
    assert _read_sidecar(root, 6) == state
    assert state["data_cursor"] == 16
    assert state["totals"] == {"accepted": 24, "excluded": 8, "pending": 0}
    assert len(engine.saved_resume_values) == 2
    assert engine.saved_resume_values[-1] == state
    restarted = _initialize(
        _make_service(monkeypatch, tmp_path, config=config, num_completed_steps=6, restored_resume=state)
    )
    later = _empty_barrier_after(state, config.algorithm)
    assert _run(restarted.service.save_checkpoint(later, optimizer_updated=False))
    assert _run(restarted.service.resume_state()) == later
    assert not restarted.engine.saved_resume_values
    assert _read_sidecar(root, 6) == later


def test_serving_preserve_globs_cover_the_frozen_export_scope():
    """The server must keep exactly the weights the trainer does not resend.

    The export scope and the server-side globs live in one module but answer
    two different questions: one names the HF checkpoint subtree, the other
    the vLLM module. A new visual family that adds one but not the other
    would leave the server expecting a resend it never gets.
    """
    from titaninfra.config import ColocatedGPUConfig, DisjointGPUConfig
    from titaninfra.rl.services.trainer import _export_prefixes

    expected = {
        "kimi_vl": (
            ("vision_tower.", "mm_projector.", "multi_modal_projector."),
            ["vision_tower.*", "multi_modal_projector.*"],
        ),
        # The native BF16 loader maps the HF vision_tower subtree to vLLM's visual module.
        "inkling2_loop": (("model.vision_tower.",), ["visual.*"]),
    }
    for family, (hf_prefixes, server_globs) in expected.items():
        assert _export_prefixes(family)[1] == hf_prefixes
        for placement in (ColocatedGPUConfig, DisjointGPUConfig):
            assert placement.serving_preserve_parameter_globs(family) == server_globs


def test_serving_preserve_globs_are_glob_patterns():
    from titaninfra.config import DisjointGPUConfig

    globs = DisjointGPUConfig.serving_preserve_parameter_globs("kimi_vl")
    assert globs == ["vision_tower.*", "multi_modal_projector.*"]
    # The Kimi model has no such module, so a glob naming it would make the
    # server refuse the weight update.
    assert not any(glob.startswith("mm_projector") for glob in globs)


@pytest.mark.parametrize("arm", ["grpo", "batch_mean", "gae"])
def test_length_trajectory_never_reaches_training_documents_or_token_count(arm):
    from titaninfra.config import CriticConfig
    from titaninfra.rl.scheduling.controller import SyncController

    options = dict(group_size=4, num_prompts_per_step=1)
    if arm == "grpo":
        algorithm = _algorithm(**options)
    elif arm == "gae":
        algorithm = _ppo_algorithm(
            **options, advantage_estimator="gae",
            critic=CriticConfig(gae_gamma=0.5, gae_lambda=0.5, value_coef=0.5),
        )
    else:
        algorithm = _ppo_algorithm(**options)
    group = _multi_turn_trainable_group("g0", rewards=(1.0, 99.0, 0.0, -1.0))
    first, cut, middle, last = group.rollouts
    start, end = cut.turns
    end = dataclasses.replace(end, completion=dataclasses.replace(end.completion, finish_reason="length"))
    # The wire finish reason is authoritative even if a custom environment
    # labels the rollout COMPLETED. Exclude both turns, including the first stop.
    cut = dataclasses.replace(cut, turns=(start, end))
    raw = dataclasses.replace(group, rollouts=(first, cut, middle, last))
    selection = SyncController(None, None, None, algorithm)._classify((raw,))
    admitted, = selection.admitted
    converted = _service_module()._build_training_sample_group(admitted, algorithm, group_index=7)
    samples = converted.training_samples

    assert [s.rollout_id.rollout_id for s in samples] == [0, 2, 3]
    assert sum(int(s.loss_mask.sum()) for s in samples) == 12
    assert (selection.accepted, selection.excluded) == (3, 1)
    assert admitted.rollouts == raw.rollouts
    if arm == "gae":
        assert admitted.advantages is None
        assert [s.rewards.sum() for s in samples] == [1.0, 0.0, -1.0]
    else:
        scale = (3 / 2) ** 0.5
        assert admitted.advantages[1] is None
        assert [s.advantage[2] for s in samples] == pytest.approx([scale, 0.0, -scale])
        assert [s.advantage[5] for s in samples] == pytest.approx([scale, 0.0, -scale])


def test_length_trajectory_cannot_use_unclassified_grpo_fallback():
    raw = _trainable_group("g0", rewards=(1.0, 0.0))
    keep, cut = raw.rollouts
    turn, = cut.turns
    turn = dataclasses.replace(turn, completion=dataclasses.replace(turn.completion, finish_reason="length"))
    raw = dataclasses.replace(raw, rollouts=(keep, dataclasses.replace(cut, turns=(turn,))))
    with pytest.raises(ValueError, match="controller"):
        _service_module()._build_training_sample_group(raw, _algorithm(), group_index=7)


def test_channel_plan_duplicate_replica_rejected_before_rendezvous(monkeypatch, tmp_path):
    config = _two_generator_config()
    fakes = _real_source_service(
        monkeypatch, tmp_path, config=config, generator_configs=[config.generator_for_replica()] * 2
    )
    service = _initialize(fakes).service
    service._transfer_factory = _service_module()._default_transfer_factory
    with pytest.raises(ValueError, match="replica"):
        _run(service.publish_weights(0))
    assert not fakes.client_factory_calls
    assert not service._transfer_engines


@pytest.mark.parametrize("fault", ["stale", "duplicate", "restart", "moved", None])
def test_channel_plan_native_worker_evidence(monkeypatch, tmp_path, fault):
    from unittest.mock import AsyncMock, Mock

    config = _two_generator_config(train=_train(ckpt_subdir=str(tmp_path / "rl-ckpt")))
    generators = [
        config.generator_for_replica(i).model_copy(update={"base_url": f"http://127.0.0.1:{18090 + i}"})
        for i in range(2)
    ]
    fakes = _real_source_service(monkeypatch, tmp_path, config=config, generator_configs=generators)
    service = _initialize(fakes).service
    service.monitoring_output = SimpleNamespace(state={}, persist=Mock())
    clients = [Mock(), Mock()]
    for i, client in enumerate(clients):
        # Each server can see its own device as cuda:0.
        row = dict(host="gpu", device="cuda:0", dp_index=0, model_world_size=1, rank=0,
                   gpu_uuid=f"GPU-{0 if fault == 'duplicate' else i}", pid=501 + i)
        live = row | dict(channel_rank=1, world_size=2, rank_offset=1)
        client.weight_channel = AsyncMock(side_effect=[
            [row | dict(channel_rank=None, world_size=None, rank_offset=None)],
            [live | ({"pid": 999} if i and fault == "restart" else {})],
            [live | ({"gpu_uuid": "GPU-other"} if i and fault == "moved" else {})],
        ])
        client.current_version = AsyncMock(return_value="stale" if i and fault == "stale" else "0")

    def factory(*, source, client, **kwargs):
        return SimpleNamespace(
            rank=0, source=source, client=client, is_sender=True, packed=False,
            packed_buffer_size_bytes=1024, packed_num_buffers=2,
            model_update_group=SimpleNamespace(rank=0, world_size=2, device="cuda:0", broadcast=Mock()),
            _sent_meta=None, _checked_iter=lambda src, meta: src.iter_full(), _post_send_sync=Mock(),
        )

    monkeypatch.setattr(_service_module(), "_default_transfer_factory", factory)
    service._transfer_factory = factory
    service._weight_client_factory = lambda g: VLLMWeightSyncClientAdapter(clients[generators.index(g)])
    from dataclasses import make_dataclass

    monkeypatch.setitem(
        sys.modules, "vllm.distributed.weight_transfer.nccl_engine",
        SimpleNamespace(NCCLWeightTransferUpdateInfo=make_dataclass("Info", ["names", "dtype_names", "shapes"])),
    )
    if fault:
        with pytest.raises((RuntimeError, ValueError), match="stale|duplicate|identity"):
            _run(service.publish_weights(0))
        with pytest.raises(TrainerStateError, match="barrier"):
            _run(service.publish_weights(0))
        assert not service.monitoring_output.state
        if fault in ("duplicate", "restart"):
            for client in clients:
                client.start_update.assert_not_called()
            return
    else:
        receipt = _run(service.publish_weights(0))
        phases = {key: value for key, value in receipt.timings.items() if key.startswith("setup/")}
        assert phases.keys() == {
            "setup/source_s", "setup/plan_s", "setup/inventory_s", "setup/rendezvous_s", "setup/ready_s"
        }
        assert all(seconds >= 0 for seconds in phases.values())
        assert sum(phases.values()) == pytest.approx(receipt.timings["build_source_s"])
        assert receipt.timings["send_weights_s"] >= receipt.timings["worker_readback_s"] >= 0
        rows = receipt.channel_workers
        assert [(r["replica_index"], r["gpu_uuid"], r["pid"]) for r in rows] == [
            (0, "GPU-0", 501), (1, "GPU-1", 502)
        ]
        assert service.monitoring_output.state["weight_publish"] == {
            "policy_version": 0, "channel_workers": list(rows)
        }
        service.monitoring_output.persist.assert_called_once()
    for client in clients:
        client.finish_update.assert_called_once_with("0")
        client.current_version.assert_awaited_once()


def test_task_pair_resume_requires_driver_sidecar_and_dcp_agreement(monkeypatch, tmp_path):
    digest = "1" * 64
    payload = dict(_barrier_state(1, 2, 1), task_pair_digest=digest, **_bound_publication())
    fakes = _resumed_service(monkeypatch, tmp_path, step=1, sidecar=payload, restored_resume=payload)
    fakes.service._task_pair_digest = digest
    _initialize(fakes)
    assert _run(fakes.service.resume_state())["task_pair_digest"] == digest
    for driver, disk, mirror in (("2" * 64, digest, digest), (digest, None, digest), (digest, digest, None)):
        fakes = _resumed_service(
            monkeypatch, tmp_path, step=1,
            sidecar=dict(payload, task_pair_digest=disk),
            restored_resume=dict(payload, task_pair_digest=mirror),
        )
        fakes.service._task_pair_digest = driver
        with pytest.raises(_service_module().TrainerStateError, match="task pair"):
            _initialize(fakes)


def test_task_pair_written_to_checkpoint_and_sidecar(monkeypatch, tmp_path):
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    fakes.service._task_pair_digest = "a" * 64
    original = fakes.engine.save_checkpoint

    def save_shards(**kwargs):
        original(**kwargs)
        step = Path(fakes.ckpt_root) / "step-1"
        (step / ".metadata").write_bytes(b"model metadata")
        (step / "__0_0.distcp").write_bytes(b"model and optimizer")
        return True
    monkeypatch.setattr(fakes.engine, "save_checkpoint", save_shards)
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    publication = _bound_publication()
    _run(fakes.service.save_checkpoint(dict(_barrier_state(1, 2, 1), **publication), optimizer_updated=True))
    proof = _read_sidecar(fakes.ckpt_root, 1)["checkpoint_integrity"]
    assert set(proof["files"]) == {".metadata", "__0_0.distcp"}
    empty = dict(_barrier_state(1, 4, 2), totals={"accepted": 4, "excluded": 4, "pending": 0},
                 weight_receipt=None, weight_verification=None)
    _run(fakes.service.save_checkpoint(empty, optimizer_updated=False))
    refreshed = _read_sidecar(fakes.ckpt_root, 1)
    assert refreshed["checkpoint_integrity"] == proof
    for key, value in publication.items():
        assert refreshed[key] == json.loads(json.dumps(value))
        assert _run(fakes.service.resume_state())[key] == value
    assert _read_sidecar(fakes.ckpt_root, 1)["task_pair_digest"] == fakes.service._resume_state.value["task_pair_digest"]
    assert fakes.service._resume_state.value["task_pair_digest"] == "a" * 64


@pytest.mark.parametrize("bad_field", [None, "cursor", "totals", "serial", "pruned"])
def test_bound_resume_allows_only_accounted_empty_steps(monkeypatch, tmp_path, bad_field):
    digest = "a" * 64
    saved = dict(_barrier_state(1, 2, 1), task_pair_digest=digest, **_bound_publication())
    later = dict(saved, data_cursor=4, step_serial=2, totals={"accepted": 4, "excluded": 4, "pending": 0})
    if bad_field == "cursor":
        later["data_cursor"] += 1
    elif bad_field == "totals":
        later["totals"].update(accepted=5, excluded=3)
    elif bad_field == "serial":
        later["step_serial"] = 0
    fakes = _resumed_service(monkeypatch, tmp_path, step=1, sidecar=later, restored_resume=saved)
    fakes.service._task_pair_digest = digest
    if bad_field == "pruned":
        (_sidecar_path(fakes.ckpt_root, 1).parent / "PRUNED_NOT_RESUMABLE.json").write_text("{}")
    if bad_field:
        with pytest.raises(_service_module().TrainerStateError, match="task pair|pruned"):
            _initialize(fakes)
    else:
        _initialize(fakes)
        resumed = _run(fakes.service.resume_state())
        assert resumed["data_cursor"] == 4 and resumed["consecutive_empty"] == 1


def _bound_publication():
    return {
        "weight_receipt": {"policy_version": 1, "weight_version": "1", "channel_workers": ({"pid": 9},)},
        "weight_verification": {"policy_version": 1, "weight_version": "1", "changed_keys": ("a",)},
    }


def test_plain_empty_draws_keep_publication_across_resume_and_replace_it_on_update(monkeypatch, tmp_path):
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    issued = dict(_barrier_state(1, 2, 1), **_bound_publication())
    assert _run(fakes.service.save_checkpoint(issued, optimizer_updated=True))
    (mirror,) = fakes.engine.saved_resume_values
    publication = json.loads(json.dumps(_bound_publication()))
    for serial in (2, 3):
        empty = dict(
            _barrier_state(1, 2 * serial, serial),
            totals={"accepted": 4, "excluded": 4 * (serial - 1), "pending": 0},
            weight_receipt=None,
            weight_verification=None,
            async_state={"cursor": 2 * serial},
        )
        saves = len(fakes.engine.saved_resume_values)
        assert _run(fakes.service.save_checkpoint(empty, optimizer_updated=False))
        assert len(fakes.engine.saved_resume_values) == saves
        assert empty["weight_receipt"] is empty["weight_verification"] is None
        assert mirror == issued
        later = _read_sidecar(fakes.ckpt_root, 1)
        assert later == {**empty, **publication}
        fakes = _initialize(_resumed_service(monkeypatch, tmp_path, step=1, sidecar=later, restored_resume=mirror))
        assert _run(fakes.service.resume_state()) == {**later, "consecutive_empty": serial - 1}

    _run(fakes.service.train(_admitted_groups(fakes), expected_version=1))
    updated = {key: dict(value, policy_version=2, weight_version="2") for key, value in publication.items()}
    next_state = dict(_barrier_state(2, 8, 4), **updated)
    assert _run(fakes.service.save_checkpoint(next_state, optimizer_updated=True))
    assert _read_sidecar(fakes.ckpt_root, 2) == next_state
    assert _read_sidecar(fakes.ckpt_root, 1) == later


@pytest.mark.parametrize("fault", ["uncommitted", "receipt", "verification"])
def test_plain_empty_refresh_rejects_unrelated_publication_without_mutation(monkeypatch, tmp_path, fault):
    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    state = dict(_barrier_state(1, 2, 1), **_bound_publication())
    empty = _barrier_state(1, 4, 2)
    if fault != "uncommitted":
        _run(fakes.service.save_checkpoint(state, optimizer_updated=True))
        key = f"weight_{fault}"
        empty[key] = dict(state[key], changed=True)
    before = _run(fakes.service.resume_state())
    mirror = fakes.service._resume_state.value
    with pytest.raises(_service_module().TrainerStateError, match="same committed policy version|publication"):
        _run(fakes.service.save_checkpoint(empty, optimizer_updated=False))
    assert _run(fakes.service.resume_state()) == before
    assert fakes.service._resume_state.value is mirror
    if fault == "uncommitted":
        assert not _sidecar_path(fakes.ckpt_root, 1).exists()
    else:
        assert _read_sidecar(fakes.ckpt_root, 1) == json.loads(json.dumps(state))


def test_plain_missing_both_records_only_tolerated_after_legacy_refresh(monkeypatch, tmp_path):
    mirror = dict(_barrier_state(1, 2, 1), **_bound_publication())
    sidecar = dict(mirror, weight_receipt=None, weight_verification=None)
    with pytest.raises(_service_module().TrainerStateError, match="publication"):
        _initialize(_resumed_service(monkeypatch, tmp_path, step=1, sidecar=sidecar, restored_resume=mirror))
    sidecar.update(step_serial=2, data_cursor=4)
    # The legacy missing-publication allowance cannot license a missing
    # accounting delta. The original artificial fixture omitted exclusions.
    with pytest.raises(TrainerStateError, match="synchronous checkpoint cursor"):
        _initialize(_resumed_service(monkeypatch, tmp_path, step=1, sidecar=sidecar, restored_resume=mirror))
    sidecar["totals"] = {"accepted": 4, "excluded": 4, "pending": 0}
    fakes = _initialize(_resumed_service(monkeypatch, tmp_path, step=1, sidecar=sidecar, restored_resume=mirror))
    assert _run(fakes.service.resume_state()) == {**sidecar, "consecutive_empty": 1}
    next_empty = dict(_barrier_state(1, 6, 3), totals={"accepted": 4, "excluded": 8, "pending": 0})
    _run(fakes.service.save_checkpoint(next_empty, optimizer_updated=False))
    later = _read_sidecar(fakes.ckpt_root, 1)
    assert later["weight_receipt"] is later["weight_verification"] is None
    assert _run(_initialize(_resumed_service(
        monkeypatch, tmp_path, step=1, sidecar=later, restored_resume=mirror
    )).service.resume_state()) == {**later, "consecutive_empty": 2}


@pytest.mark.parametrize("key", ["weight_receipt", "weight_verification"])
@pytest.mark.parametrize("fault", [None, "missing", "null", "payload", "version"])
def test_plain_publication_must_match_dcp(monkeypatch, tmp_path, key, fault):
    _assert_publication_matches_dcp(monkeypatch, tmp_path, key, fault, bound=False)


@pytest.mark.parametrize("key", ["weight_receipt", "weight_verification"])
@pytest.mark.parametrize("fault", [None, "missing", "null", "payload", "version"])
def test_bound_publication_must_match_dcp(monkeypatch, tmp_path, key, fault):
    _assert_publication_matches_dcp(monkeypatch, tmp_path, key, fault, bound=True)


def _assert_publication_matches_dcp(monkeypatch, tmp_path, key, fault, *, bound):
    saved = dict(_barrier_state(1, 2, 1), **_bound_publication())
    if bound:
        saved["task_pair_digest"] = "a" * 64
    sidecar = json.loads(json.dumps(saved))
    if fault == "missing":
        del sidecar[key]
    elif fault == "null":
        sidecar[key] = None
    elif fault == "payload":
        sidecar[key]["unexpected"] = 99
    elif fault == "version":
        sidecar[key]["weight_version"] = saved[key]["weight_version"] = "0"
    fakes = _resumed_service(monkeypatch, tmp_path, step=1, sidecar=sidecar, restored_resume=saved)
    fakes.service._task_pair_digest = saved.get("task_pair_digest")
    if fault:
        with pytest.raises(_service_module().TrainerStateError, match="publication"):
            _initialize(fakes)
    else:
        _initialize(fakes)
        assert _run(fakes.service.resume_state())[key] == sidecar[key]


@pytest.mark.parametrize("dp_rank", [0, 1])
def test_balanced_grid_moves_the_whole_leaf_and_preserves_the_denominator(monkeypatch, tmp_path, dp_rank):
    import torch

    assert "balance_packed_rows" not in _config().model_dump()
    with pytest.raises(ValueError, match="balance_packed_rows"):
        _config(balance_packed_rows=True)
    config = _config(model=_model(dp_replicate=2, dp_shard=1, ep=1), balance_packed_rows=True)
    create = _FakeMicrobatch.__init__

    def initialize(leaf, tag, **kwargs):
        create(leaf, tag, **kwargs)
        heavy = tag.endswith("-d0")
        leaf.loss_token_counts = torch.tensor([6 if heavy else 1])
        leaf.routing_token_counts = torch.tensor([9 if heavy else 2])
        leaf.model_kwargs = {"routing_payload": object()}

    monkeypatch.setattr(_FakeMicrobatch, "__init__", initialize)
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=config, dp_size=2, dp_rank=dp_rank))
    result = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))
    assert result.metrics["packing/changed"] == 1
    assert result.metrics["packing/after/loss_tokens/rank_total_tail"] == 0
    call = next(c for c in fakes.engine.calls if c[0] == "forward_backward")
    batch = fakes.batcher.last_batch
    assert call[2] is batch.global_loss_token_counts and call[3] is batch.global_routing_token_counts
    assert sorted(int(group[0].loss_token_counts[0]) for group in call[1]) == [1, 6]
    for index, group in enumerate(call[1]):
        original = batch.microbatch_groups[index][0]
        assert any(group[0] is leaf for leaf in original)
        assert sum(leaf.preprocessed for leaf in original) == 1
    assert fakes.batcher.released == 1


@pytest.mark.parametrize("binding", ["task", "draft"])
@pytest.mark.parametrize("fault", ["missing", "stale"])
@pytest.mark.parametrize("field", ["weight_receipt", "weight_verification"])
def test_bound_update_rejects_incomplete_publication_before_save(monkeypatch, tmp_path, binding, fault, field):
    from types import SimpleNamespace

    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    if binding == "task":
        fakes.service._task_pair_digest = "a" * 64
    else:
        fakes.service._mtp = SimpleNamespace(receipt=lambda step: {"policy_version": step, "draft_version": step})
    issued = dict(_barrier_state(1, 2, 1), **_bound_publication())
    if fault == "missing":
        del issued[field]
    else:
        issued[field]["weight_version"] = "0"
    before = _run(fakes.service.resume_state())
    with pytest.raises(TrainerStateError, match=f"publication {field}"):
        _run(fakes.service.save_checkpoint(issued, optimizer_updated=True))
    assert not fakes.engine.saved_resume_values
    assert _run(fakes.service.resume_state()) == before


def test_unbound_mini_draft_commit_and_empty_cursor_keep_the_same_dcp(monkeypatch, tmp_path):
    from types import SimpleNamespace

    fakes = _initialize(_make_service(monkeypatch, tmp_path))
    original = fakes.engine.save_checkpoint

    def save_shards(**kwargs):
        original(**kwargs)
        step = Path(fakes.ckpt_root) / "step-1"
        (step / ".metadata").write_bytes(b"model metadata")
        (step / "__0_0.distcp").write_bytes(b"model, draft and both optimizers")
        return True

    monkeypatch.setattr(fakes.engine, "save_checkpoint", save_shards)
    _run(fakes.service.train(_admitted_groups(fakes), expected_version=0))
    draft = {"policy_version": 1, "draft_version": 1, "asset_sha256": "a" * 64, "recipe_sha256": "b" * 64}
    fakes.service._mtp = SimpleNamespace(receipt=lambda step: draft.copy())
    state = dict(_barrier_state(1, 2, 1), **_bound_publication())
    _run(fakes.service.save_checkpoint(state, optimizer_updated=True))
    saved = _read_sidecar(fakes.ckpt_root, 1)
    assert saved["inkling2_mtp"] == fakes.service._resume_state.value["inkling2_mtp"] == draft
    assert set(saved["checkpoint_integrity"]["files"]) == {".metadata", "__0_0.distcp"}
    assert "task_pair_digest" not in saved

    empty = dict(_barrier_state(1, 4, 2), totals={"accepted": 4, "excluded": 4, "pending": 0})
    _run(fakes.service.save_checkpoint(empty, optimizer_updated=False))
    later = _read_sidecar(fakes.ckpt_root, 1)
    for field in ("weight_receipt", "weight_verification", "checkpoint_integrity", "inkling2_mtp"):
        assert later[field] == saved[field]
    assert later["data_cursor"] == 4
    fakes.service._resume_state.loaded = fakes.engine.saved_resume_values[-1]
    fakes.service._restore_joint_state(fakes.engine)
    assert _run(fakes.service.resume_state())["consecutive_empty"] == 1
    fakes.service._mtp = SimpleNamespace(receipt=lambda step: dict(draft, draft_version=0))
    with pytest.raises(_service_module().TrainerStateError, match="draft changed"):
        _run(fakes.service.save_checkpoint(empty, optimizer_updated=False))
    assert _read_sidecar(fakes.ckpt_root, 1) == later
    assert fakes.service._joint_state["inkling2_mtp"] == draft
    assert fakes.service._resume_state.value["inkling2_mtp"] == draft


@pytest.mark.parametrize(
    "free,threshold,expected", [(50, 0.06, True), (60, 0.06, False), (90, 0.06, False), (5, None, False)]
)
def test_warm_cache_release_is_local_and_opt_in(monkeypatch, tmp_path, free, threshold, expected):
    import torch

    payload = _config(train=_train(ckpt_subdir=str(tmp_path / "rl-ckpt"))).model_dump()
    payload["resources"]["trainer_cache_release_free_fraction"] = threshold
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=RLConfig.model_validate(payload)))
    module = _service_module()
    events = []

    def memory(device):
        assert device == "local-device"
        events.append("sample")
        return (free + 29 if "release" in events else free), 1000

    def release():
        events.append("release")
        return _release_stats(reserved_before=110, reserved_after=77, released_reserved=33)

    monkeypatch.setattr(module, "_get_local_device", lambda: "local-device")
    monkeypatch.setattr(torch.cuda, "mem_get_info", memory)
    monkeypatch.setattr(module, "_release_unused_cuda_memory", release)
    first = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))
    assert not events and not any(key.startswith("memory/cache_") for key in first.metrics)
    second = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=1))
    assert second.policy_version == 2
    assert [call[0] for call in fakes.engine.calls].count("optim_step") == 2
    if threshold is None:
        assert not events and not any(key.startswith("memory/cache_") for key in second.metrics)
    else:
        assert events == (["sample", "release", "sample"] if expected else ["sample"])
        if expected:
            assert second.metrics["memory/cache_device_free_after_bytes"] == free + 29
            assert second.metrics["memory/cache_reserved_before_bytes"] == 110
            assert second.metrics["memory/cache_reserved_after_bytes"] == 77
            assert second.metrics["memory/cache_allocated_before_bytes"] == 70
            assert second.metrics["memory/cache_allocated_after_bytes"] == 70
        else:
            assert "memory/cache_device_free_after_bytes" not in second.metrics
        assert second.metrics["memory/cache_device_free_bytes"] == free
        assert second.metrics["memory/cache_device_total_bytes"] == 1000
        assert second.metrics["memory/cache_release_triggered"] == int(expected)
        assert second.metrics["memory/cache_released_reserved_bytes"] == (33 if expected else 0)
        assert second.metrics["memory/cache_check_seconds"] >= 0


def test_post_step_cache_guard_runs_after_the_warm_optimizer_commit(monkeypatch, tmp_path):
    payload = _config(train=_train(ckpt_subdir=str(tmp_path / "rl-ckpt"))).model_dump()
    payload["resources"].update(
        trainer_cache_release_free_fraction=0.06, trainer_post_step_cache_release_free_fraction=0.04
    )
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=RLConfig.model_validate(payload)))
    observed = []

    def check(threshold):
        observed.append((threshold, fakes.service._version, fakes.engine.num_completed_steps))
        return {"memory/cache_release_triggered": int(threshold == 0.04)}

    monkeypatch.setattr(_service_module(), "_check_trainer_cache", check)
    first = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))
    assert not observed and not any("post_step_cache" in key for key in first.metrics)
    second = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=1))
    assert observed == [(0.06, 1, 1), (0.04, 2, 2)]
    assert second.policy_version == 2
    assert second.metrics["memory/cache_release_triggered"] == 0
    assert second.metrics["memory/post_step_cache_release_triggered"] == 1


@pytest.mark.parametrize("warm", [False, True])
def test_tail_cache_only_before_last_warm_microbatch(monkeypatch, tmp_path, warm):
    module = _service_module()
    payload = _config(train=_train(ckpt_subdir=str(tmp_path / "rl-ckpt"))).model_dump()
    payload["resources"]["trainer_tail_cache_release_free_fraction"] = 0.04
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=RLConfig.model_validate(payload)))
    model = torch.nn.Identity()
    events = []
    model.register_forward_pre_hook(lambda *_: events.append("model"))
    fakes.engine.model_parts = [model]
    original = fakes.engine.forward_backward

    def forward(**kwargs):
        for group in kwargs["microbatch_groups"]:
            for _ in group:
                model(torch.zeros(1))
        return original(**kwargs)

    def check(value):
        assert value == 0.04
        events.append("cache")
        return {"memory/cache_release_triggered": 1, "memory/cache_released_reserved_bytes": 33}

    monkeypatch.setattr(fakes.engine, "forward_backward", forward)
    monkeypatch.setattr(module, "_check_trainer_cache", check)
    if warm:
        _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))
        events.clear()
    result = _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=int(warm)))
    count = events.count("model")
    assert count >= 2
    if warm:
        assert events == ["model"] * (count - 1) + ["cache", "model"]
        assert result.metrics["memory/tail_cache_release_triggered"] == 1
        assert result.metrics["memory/tail_cache_released_reserved_bytes"] == 33
        assert result.metrics["memory/tail_cache_microbatch"] == count
    else:
        assert events == ["model"] * count
        assert not any(key.startswith("memory/tail_cache_") for key in result.metrics)
    assert not any(key.startswith("memory/cache_") for key in result.metrics)
    assert len(model._forward_pre_hooks) == 1


def test_tail_cache_disabled_single_microbatch_and_failure_cleanup(monkeypatch):
    module = _service_module()
    model = torch.nn.Identity()
    engine = SimpleNamespace(model_parts=[model])
    metrics = {}

    def fail(_):
        raise RuntimeError("tail cache sample failed")

    monkeypatch.setattr(module, "_check_trainer_cache", fail)
    for threshold, version, count in ((None, 1, 2), (0.04, 1, 1), (0.04, 0, 2)):
        with module._tail_cache_guard(engine, threshold, version, count, metrics):
            assert not model._forward_pre_hooks
    with pytest.raises(RuntimeError, match="sample failed"):
        with module._tail_cache_guard(engine, 0.04, 1, 2, metrics):
            model(torch.zeros(1))
            model(torch.zeros(1))
    assert not model._forward_pre_hooks and not metrics
    with pytest.raises(TrainerStateError, match="microbatch count"):
        with module._tail_cache_guard(engine, 0.04, 1, 2, metrics):
            model(torch.zeros(1))
    assert not model._forward_pre_hooks


@pytest.mark.parametrize("fault", [None, "cursor", "serial", "accepted", "excluded", "pending", "bool", "missing"])
def test_plain_sync_resume_binds_cursor_and_totals_to_physical_mirror(monkeypatch, tmp_path, fault):
    issued = dict(_barrier_state(1, 2, 1), **_bound_publication())
    sidecar = json.loads(json.dumps(issued))
    if fault == "cursor":
        sidecar["data_cursor"] += 2
    elif fault == "serial":
        sidecar["step_serial"] += 1
    elif fault in ("accepted", "excluded", "pending"):
        sidecar["totals"][fault] += 1
    elif fault == "bool":
        sidecar["totals"]["pending"] = False
    elif fault == "missing":
        del issued["data_cursor"]
    fakes = _resumed_service(monkeypatch, tmp_path, step=1, sidecar=sidecar, restored_resume=issued)
    if fault is not None:
        with pytest.raises(TrainerStateError, match="synchronous checkpoint"):
            _initialize(fakes)
    else:
        _initialize(fakes)
        assert _run(fakes.service.resume_state()) == sidecar


def test_plain_sync_resume_preserves_private_exact_checkpoint_without_publication(monkeypatch, tmp_path):
    # The private training diagnostic owns its own cursor origin and scope.
    state = dict(_barrier_state(1, 1, 1), visual_replay_binding={"horizon": 2})
    fakes = _initialize(_resumed_service(monkeypatch, tmp_path, step=1, sidecar=state, restored_resume=state))
    assert _run(fakes.service.resume_state()) == state


@pytest.mark.parametrize("fault", ["physical_version", "pending"])
def test_plain_sync_resume_rejects_matching_invalid_barriers(monkeypatch, tmp_path, fault):
    state = _barrier_state(1, 2, 1)
    if fault == "physical_version":
        state["policy_version"] = 2
    else:
        state["totals"]["pending"] = 1
    with pytest.raises(TrainerStateError, match="synchronous checkpoint"):
        _initialize(_resumed_service(monkeypatch, tmp_path, step=1, sidecar=state, restored_resume=state))


@pytest.mark.parametrize("fault", ["stale_sidecar", "same_cursor_exclusions", "pending", "missing_sidecar"])
def test_plain_sync_refresh_checks_physical_cursor_before_mutation(monkeypatch, tmp_path, fault):
    issued = _barrier_state(1, 2, 1)
    fakes = _initialize(_resumed_service(monkeypatch, tmp_path, step=1, sidecar=issued, restored_resume=issued))
    path = _sidecar_path(fakes.ckpt_root, 1)
    (path.parent / ".metadata").touch()
    valid = dict(_barrier_state(1, 4, 2), totals={"accepted": 4, "excluded": 4, "pending": 0})
    if fault == "stale_sidecar":
        _write_sidecar(fakes.ckpt_root, 1, valid)
    elif fault == "same_cursor_exclusions":
        valid.update(data_cursor=2, step_serial=1)
    elif fault == "pending":
        valid["totals"]["pending"] = 1
    elif fault == "missing_sidecar":
        path.unlink()
    disk_before = path.read_bytes() if path.exists() else None
    with pytest.raises(TrainerStateError, match="synchronous checkpoint"):
        _run(fakes.service.save_checkpoint(valid, optimizer_updated=False))
    assert (path.read_bytes() if path.exists() else None) == disk_before
    assert _run(fakes.service.resume_state()) == issued
    assert fakes.service._resume_state.value == issued


def test_logs_only_mirrors_update_and_empty_without_sidecar(monkeypatch, tmp_path):
    root = tmp_path / "rl-ckpt"
    config = _config(train=_train(ckpt_subdir=str(root), logging={"save_weights": False}))
    fakes = _initialize(_make_service(monkeypatch, tmp_path, config=config))
    service = fakes.service
    _run(service.train(_admitted_groups(fakes), expected_version=0))
    first = _barrier_state(1, 2, 1)
    assert _run(service.save_checkpoint(first, optimizer_updated=True)) is False
    assert _run(service.resume_state()) == first
    assert not (root / "step-1").exists()
    path = root / "step-1" / "rl_state.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"read-only sentinel")
    empty = dict(_barrier_state(1, 4, 2), totals={"accepted": 4, "excluded": 4, "pending": 0})
    assert _run(service.save_checkpoint(empty, optimizer_updated=False)) is False
    assert _run(service.resume_state()) == empty
    assert path.read_bytes() == b"read-only sentinel"
    with pytest.raises(TrainerStateError, match="save_weights"):
        _run(service.save_checkpoint(empty, optimizer_updated=False, force=True))
    assert not any(c[0] == "save_checkpoint" for c in fakes.engine.calls)


@pytest.mark.parametrize(
    "counts", [(torch.tensor([8, 0]), torch.tensor([22])), (torch.tensor([8]), torch.tensor([[22]]))]
)
def test_rejects_extra_objectives_before_forward(monkeypatch, tmp_path, counts):
    fakes = _initialize(_make_service(monkeypatch, tmp_path, batch_token_counts=counts))
    with pytest.raises(ValueError, match="unsupported shape"):
        _run(fakes.service.train_with_metrics(_admitted_groups(fakes), expected_version=0))
    assert fakes.engine.num_completed_steps == 0


@pytest.mark.parametrize("artifact", ["sidecar", "dcp"])
def test_legacy_filtered_cursor_cannot_resume_on_raw_stream(monkeypatch, tmp_path, artifact):
    records = {key: _barrier_state(1, 2, 1) for key in ("sidecar", "dcp")}
    records[artifact]["prompt_filter"] = {"selected_ids": ["first", "fourth"]}
    root = str(tmp_path / "rl-ckpt")
    _write_sidecar(root, 1, records["sidecar"])
    fakes = _make_service(
        monkeypatch, tmp_path, config=_config(train=_train(ckpt_subdir=root)),
        num_completed_steps=1, restored_resume=records["dcp"],
    )
    with pytest.raises(TrainerStateError, match="prompt_filter"):
        _initialize(fakes)


def test_whole_update_attributes_actual_multiturn_and_truncated_loss_tokens(monkeypatch, tmp_path):
    from dataclasses import replace

    from torchtitan.rl.trainer.batcher import Batcher

    from titaninfra.rl.services.policy_age import LOSS_TOKENS_BY_POLICY_AGE

    fakes = _initialize(_make_service(monkeypatch, tmp_path, real_bridge=True))
    fakes.service._version = fakes.engine.num_completed_steps = 1
    fresh = _trainable_group("fresh", policy_version=1)
    older = _multi_turn_trainable_group("older", policy_version=0)
    candidate = older.rollouts[0]
    clipped_turn = replace(candidate.turns[1], completion=replace(candidate.turns[1].completion, finish_reason="length"))
    truncated = replace(candidate, turns=(candidate.turns[0], clipped_turn))
    older = replace(older, rollouts=(*older.rollouts, truncated), advantages=(1.0, -1.0, None))
    batcher = Batcher.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=fakes.service._batcher_kwargs["num_tokens_per_microbatch_per_dp_rank"],
        max_context_length=fakes.service._batcher_kwargs["max_context_length"],
        num_prompts_per_train_step=2,
        dp_degree=1,
        pad_id=0,
        temperature=0.8,
    )
    monkeypatch.setattr(fakes.service, "_batcher_for_group_count", lambda _: batcher)
    result = _run(fakes.service.train_with_metrics((fresh, older), expected_version=1))
    assert result.policy_version == 2
    assert result.metrics["batch/num_loss_tokens"] == 12
    assert result.metrics[LOSS_TOKENS_BY_POLICY_AGE] == {"0": 4, "1": 8}
