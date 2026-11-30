"""Typed RL configuration models.

All new RL configs use Pydantic v2 with ``extra="forbid"`` and ``frozen=True``
so misspelled or mutated fields fail loudly at construction time.
"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from titaninfra.config.model import ModelConfig
from titaninfra.config.train import TrainConfig
from titaninfra.rl.backends.vllm.config import (
    DEFAULT_SERVER_MAX_MODEL_LEN,
    VLLMConfig,
)
from titaninfra.rl.environments.function import FunctionEnvConfig
from titaninfra.rl.expert_replay import ExpertReplayConfig

__all__ = [
    "DiagnosticsConfig",
    "EvaluationConfig",
    "ExpertReplayConfig",
    "GRPOConfig",
    "RLConfig",
    "RendererConfig",
    "RolloutConfig",
    "RolloutTestConfig",
    "MonarchConfig",
    "ScheduleMode",
    "SyncConfig",
    "StabilityConfig",
    "VLLMWeightConfig",
    "FunctionRubricConfig",
]

_TRUSTED_IMPORT_PATH = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
    r":[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
)


class GRPOConfig(BaseModel):
    """Hyperparameters for GRPO training.

    ``name`` discriminates the algorithm registry entry ("grpo" ->
    ``(GRPOConfig, GRPOAlgorithm)``) when external algorithms join.
    ``loss_reduction`` admits both the P2 production ``token_mean`` and the
    P1-oracle ``sequence_mean`` reference mode so existing domain tests stay
    constructible; the default remains the P1 reference value, and the root
    :class:`RLConfig` requires an explicit ``token_mean`` selection for P2
    production recipes.

    Integer fields are strict (``True``/``False`` and floats are rejected
    instead of lax-coerced) and boolean input to the float fields is
    rejected for the same reason.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Literal["grpo"] = "grpo"
    group_size: int = Field(strict=True, ge=2)
    num_prompts_per_step: int = Field(strict=True, ge=1)
    clip_epsilon: float = Field(gt=0)
    kl_coef: float = Field(ge=0)
    normalize_advantage: bool
    advantage_epsilon: float = Field(gt=0)
    loss_reduction: Literal["token_mean", "sequence_mean"] = "sequence_mean"
    num_loss_chunks: int = Field(default=1, strict=True, ge=1)
    """Sequence chunks for lm_head + loss; 1 keeps unchunked full logits."""
    expert_replay: ExpertReplayConfig = Field(default_factory=ExpertReplayConfig)
    """MoE routed-expert capture/replay switch (R3); the default keeps the
    legacy behavior with no server flag and no response-field parsing."""

    @field_validator("clip_epsilon", "kl_coef", "advantage_epsilon", mode="before")
    @classmethod
    def _reject_bool_for_floats(cls, value: Any) -> Any:
        # lax coercion would silently turn True into 1.0; numeric algorithm
        # fields must be actual numbers.
        if isinstance(value, bool):
            raise ValueError(f"value must be a number, not a boolean: {value!r}")
        return value


class RolloutConfig(BaseModel):
    """Sampling parameters and token/turn budgets for behavior rollouts.

    P2 only supports the controlled sampling point ``temperature=1``,
    ``top_p=1``, ``top_k=0`` with ``processed_logprobs``; the root
    :class:`RLConfig` enforces that exact point so processed behavior
    logprobs stay synonymous with canonical raw logprobs.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature: float = Field(ge=0, allow_inf_nan=False)
    top_p: float = Field(gt=0, le=1, allow_inf_nan=False)
    top_k: int = Field(strict=True, ge=0)
    max_prompt_tokens: int = Field(strict=True, ge=1)
    max_response_tokens: int = Field(strict=True, ge=1)
    logprobs_mode: Literal["processed_logprobs"]
    seed: int = Field(strict=True, ge=0)

    @field_validator("temperature", "top_p", mode="before")
    @classmethod
    def _reject_bool_for_floats(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"value must be a number, not a boolean: {value!r}")
        return value


DEFAULT_COLOCATED_GPU_MEMORY_UTILIZATION = 0.40


class MonarchConfig(BaseModel):
    """Monarch resource topology for the synchronous P2 run.

    PD/EPD separation is an explicit non-goal of this phase; any field
    alluding to it is unknown and rejected by ``extra="forbid"``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    trainer_gpus: int = Field(strict=True, ge=1)
    generator_gpus: int = Field(strict=True, ge=1)
    rollout_workers: int = Field(strict=True, ge=1)
    max_concurrent_rollouts: int = Field(strict=True, ge=1)
    colocate_generators: bool = Field(default=False, strict=True)
    """Reuse trainer cards for single-GPU vLLM replicas with native sleep/wake."""
    colocated_gpu_memory_utilization: float = Field(
        default=DEFAULT_COLOCATED_GPU_MEMORY_UTILIZATION, gt=0, lt=1, allow_inf_nan=False
    )
    """vLLM memory target only on cards shared with the resident trainer."""
    max_concurrent_rollout_groups: int = Field(default=1, strict=True, ge=1)
    """How many rollout groups of one step may run at once.

    The default ``1`` keeps the legacy strictly serial per-group rollout.
    Above ``1`` the controller fans the step's groups out under a semaphore,
    so ``max_concurrent_rollouts`` must cover ``group_size`` siblings per
    inflight group; that bound is what keeps the vLLM ``max-num-seqs``
    derivation (``max_concurrent_rollouts / generator_gpus`` per replica)
    honest for the actual simultaneous sibling count. The root
    :class:`RLConfig` enforces both the slot bound and
    ``max_concurrent_rollout_groups <= algorithm.num_prompts_per_step``.
    """
    startup_timeout_seconds: float = Field(default=600.0, gt=0, allow_inf_nan=False)
    """Overall budget for one :class:`~titaninfra.rl.runtime.MonarchRuntime`
    construction (mesh spawns, elastic env, actor spawns, service bring-up).

    A single overall budget — not a per-stage one. When provisioning exceeds
    it, the pending start is cancelled and the partially provisioned runtime
    is torn down with :attr:`shutdown_timeout_seconds` before a
    ``RuntimeError`` names the wedged phase and this budget."""
    shutdown_timeout_seconds: float = Field(default=120.0, gt=0, allow_inf_nan=False)
    """Overall budget for one teardown (abort or ``close()``): every actor
    close and mesh stop shares this budget through one remaining-deadline
    accounting, never an independent per-actor/per-mesh timeout (which would
    multiply the teardown by the item count). A wedged item is cancelled at
    the deadline, recorded, and never prevents the remaining cleanup."""
    device_ids: tuple[str, ...] | None = Field(default=None)
    """Explicit CUDA device ids consumed by the Monarch runtime.

    Each entry must be a numeric string (e.g. ``("1", "2", "3")``); the tuple
    must be non-empty and duplicate-free, and the given order is preserved
    (the runtime assigns trainer GPUs first, then generator GPUs). ``None``
    (the default) keeps automatic device selection.
    """

    @field_validator("device_ids", mode="before")
    @classmethod
    def _validate_device_ids(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise ValueError(
                "device_ids must be a sequence of numeric strings or None, "
                f"got {value!r}"
            )
        ids = list(value)
        if not ids:
            raise ValueError("device_ids must be non-empty when set")
        for device_id in ids:
            # bool first: True is an int subclass, not a device id string.
            if (
                isinstance(device_id, bool)
                or not isinstance(device_id, str)
                or not device_id.isdigit()
            ):
                raise ValueError(
                    "device_ids entries must be numeric strings, "
                    f"got {device_id!r}"
                )
        if len(set(ids)) != len(ids):
            raise ValueError(f"device_ids must be unique, got {tuple(ids)!r}")
        return tuple(ids)

    @field_validator(
        "startup_timeout_seconds",
        "shutdown_timeout_seconds",
        "colocated_gpu_memory_utilization",
        mode="before",
    )
    @classmethod
    def _reject_bool_for_numbers(cls, value: Any) -> Any:
        # lax coercion would silently turn True into 1.0; infra budgets and
        # memory fractions must be actual numbers.
        if isinstance(value, bool):
            raise ValueError(f"value must be a number, not a boolean: {value!r}")
        return value


class RendererConfig(BaseModel):
    """Pure-Python family template selection for SFT/RL rendering."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    family: Literal["kimi_vl"] = "kimi_vl"


class RolloutTestConfig(BaseModel):
    """Optional preflight rollout test, run before any training step.

    When configured, the facade rolls ``sample_count`` prompts through the
    runtime's frozen-policy rollout test (no optimizer update, no weight
    publish) and scores the mean reward as ``accuracy``. An accuracy at or
    above ``max_accuracy`` means the prompts cannot move the optimizer (too
    easy or already saturated): the run stops loud with manifest evidence
    before the first optimizer update. ``None`` (the default on
    :class:`RLConfig`) keeps the legacy no-preflight behavior.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_count: int = Field(default=16, strict=True, ge=1)
    """Number of prompts; divisible by ``algorithm.num_prompts_per_step``."""
    max_accuracy: float = Field(default=0.99, gt=0, le=1, allow_inf_nan=False)
    max_truncation_rate: float | None = Field(
        default=None, ge=0, le=1, allow_inf_nan=False
    )
    """Optional inclusive preflight rejection threshold for length truncation."""

    @field_validator("max_accuracy", "max_truncation_rate", mode="before")
    @classmethod
    def _reject_bool_for_floats(cls, value: Any) -> Any:
        # lax coercion would silently turn True into 1.0; numeric threshold
        # fields must be actual numbers.
        if isinstance(value, bool):
            raise ValueError(f"value must be a number, not a boolean: {value!r}")
        return value


class DiagnosticsConfig(BaseModel):
    """Switches for optional heavy diagnostics artifacts.

    ``record_rollouts`` gates only the complete raw rollout JSONL dump.
    Training scalar metrics and sample identity are always recorded and can
    never be switched off through this config. The default (``False``) keeps
    the legacy no-rollout-artifact behavior.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    record_rollouts: bool = Field(default=False, strict=True)
    """Persist the full raw rollout JSONL; metrics and sample identity stay
    always-on regardless of this switch."""
    weight_ulp_sample_size: int = Field(default=1024, strict=True, ge=1)
    """Deterministic per-tensor sample budget for served-weight ULP metrics."""
    logprob_ulp: bool = Field(default=False, strict=True)
    """Recompute per-token logprobs from existing logits for ULP diagnostics."""


class EvaluationConfig(BaseModel):
    """Periodic fixed-sample evaluation under the frozen policy.

    Every ``interval`` committed optimizer updates, after the final update
    when that version has not just been evaluated, and once before training
    when ``before_training`` is set, the runtime rolls ``sample_count`` prompts
    from the fixed trusted ``dataset`` through the frozen-policy
    ``freeze_step`` path: no optimizer update, no weight publish and no
    advance of the training data cursor. Reported rewards carry a bootstrap
    confidence interval bounded by ``bootstrap_samples`` resamples. This is
    independent of ``rollout_test`` (the preflight saturation gate) and of
    training admission.

    Integer fields are strict (``True``/``False`` and floats are rejected
    instead of lax-coerced); ``sample_count`` must additionally be divisible
    by ``algorithm.num_prompts_per_step`` so every evaluation batch matches the
    freeze_step runtime contract.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: str = Field(min_length=1)
    """Trusted ``module:attr`` import path of the fixed evaluation dataset."""
    dataset_kwargs: dict[str, Any] = Field(default_factory=dict)
    """Keyword arguments handed to the trusted dataset config or factory.

    Keys must be strings and the mapping must be JSON-serializable because
    the recipe dump — kwargs included — is hashed into the resolved config.
    The default empty mapping keeps legacy default-construction semantics.
    """
    sample_count: int = Field(default=16, strict=True, ge=1)
    """Number of prompts; divisible by ``algorithm.num_prompts_per_step``."""
    interval: int = Field(default=8, strict=True, ge=1)
    """Committed optimizer updates between two frozen-policy evaluations."""
    before_training: bool = Field(default=True, strict=True)
    """Also evaluate once before the first optimizer update."""
    bootstrap_samples: int = Field(default=10000, strict=True, ge=100)
    """Bootstrap resamples bounding the reported confidence interval."""

    @field_validator("dataset")
    @classmethod
    def _validate_dataset_path(cls, value: str) -> str:
        if not _TRUSTED_IMPORT_PATH.fullmatch(value):
            raise ValueError(
                "evaluation.dataset must be a trusted 'module:attr' import "
                f"path, got {value!r}"
            )
        return value

    @field_validator("dataset_kwargs", mode="before")
    @classmethod
    def _validate_dataset_kwargs(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            raise ValueError(f"dataset_kwargs must be a mapping, got {value!r}")
        for key in value:
            # bool first: True is an int subclass and json.dumps would
            # silently stringify it.
            if isinstance(key, bool) or not isinstance(key, str):
                raise ValueError(f"dataset_kwargs keys must be strings, got {key!r}")
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"dataset_kwargs must be JSON-serializable: {exc}"
            ) from exc
        return value


class ScheduleMode(str, Enum):
    """Named synchronous transaction plans, independent of device placement."""

    STATIC_DISJOINT = "static_disjoint"
    COLOCATED_SLEEP = "colocated_sleep"


class SyncConfig(BaseModel):
    """Strictly synchronous schedule marker.

    P2 runs rollout, update and weight swap strictly in sequence; the bounded
    asynchronous knobs (window, max policy age, stale policy, pending
    snapshots) only enter through a future ``AsyncConfig`` type. The
    infrastructure knobs are the empty-step budget and the zero-variance
    warning threshold. The budget bounds consecutive COMMITTED steps with
    ``optimizer_updated=False`` while waiting for real optimizer updates; the
    warning threshold makes a saturated or insufficiently varied dataset visible
    without changing update accounting. Both must be strictly positive.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: ScheduleMode = ScheduleMode.STATIC_DISJOINT
    """Select the phase plan; device placement remains a resource concern."""
    max_consecutive_empty_steps: int = Field(default=8, strict=True, ge=1)
    zero_variance_warning_threshold: int = Field(default=4, strict=True, ge=1)
    """Consecutive zero-variance streak length that emits a warning."""


class StabilityConfig(BaseModel):
    """Consistency gate thresholds; the recipe must state them explicitly."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["strict_native", "freeze_policy", "replay_rollout"] = "strict_native"
    max_abs_logprob_diff: float = Field(ge=0, allow_inf_nan=False)
    max_k3_kl: float = Field(ge=0, allow_inf_nan=False)


class VLLMWeightConfig(BaseModel):
    """Official vLLM weight-transfer data-plane selection.

    Only the ``nccl`` backend validated on the target vLLM 0.33.1 build is
    admitted; ``nccl_m2n`` stays unexposed until Kimi ownership/layout
    evidence exists.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Literal["nccl"] = "nccl"
    transfer_dtype: Literal["bfloat16"] = "bfloat16"
    nccl_base_port: int = Field(default=29500, ge=1, le=65535, strict=True)
    """Base rendezvous port; replica ``i`` uses ``nccl_base_port + i``."""


class FunctionRubricConfig(BaseModel):
    """Trusted reward function given as an explicit import path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fn: str = Field(min_length=1)


class RLConfig(BaseModel):
    """Root public recipe for P2 synchronous RL.

    The existing :class:`ModelConfig` and :class:`TrainConfig` instances are
    nested unchanged — the exact same objects are shared, with no
    ``RLModelConfig``/``RLTrainConfig`` copies and no field translation.
    ``renderer`` records the native family-template selection independently
    of the RL algorithm; its concrete value is included in resolved configs.
    ``evaluation`` and ``diagnostics`` default to ``None`` /
    :class:`DiagnosticsConfig` respectively, so legacy recipes need no new
    fields and resolve to the legacy behavior (no periodic evaluation, no
    raw rollout JSONL).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: ModelConfig
    train: TrainConfig
    renderer: RendererConfig = Field(default_factory=RendererConfig)
    algorithm: GRPOConfig
    environment: FunctionEnvConfig
    rubric: FunctionRubricConfig
    rollout: RolloutConfig
    resources: MonarchConfig
    generator: VLLMConfig
    weights: VLLMWeightConfig
    schedule: SyncConfig
    stability: StabilityConfig
    rollout_test: RolloutTestConfig | None = None
    """Optional preflight rollout test; ``None`` keeps the legacy no-preflight
    behavior."""
    evaluation: EvaluationConfig | None = None
    """Optional periodic fixed-sample evaluation under the frozen policy;
    ``None`` keeps the legacy no-evaluation behavior."""
    diagnostics: DiagnosticsConfig = Field(default_factory=DiagnosticsConfig)
    """Optional heavy diagnostics artifacts; the default records training
    scalar metrics and sample identity but not the raw rollout JSONL."""

    @model_validator(mode="after")
    def _validate_recipe(self) -> RLConfig:
        if self.schedule.mode is ScheduleMode.COLOCATED_SLEEP:
            if not self.resources.colocate_generators:
                raise ValueError(
                    "schedule.mode='colocated_sleep' requires "
                    "resources.colocate_generators=True"
                )
            if not self.generator.enable_sleep_mode:
                raise ValueError(
                    "schedule.mode='colocated_sleep' requires "
                    "generator.enable_sleep_mode=True"
                )
            if self.generator.sleep_level != 1:
                raise ValueError(
                    "P2 schedule.mode='colocated_sleep' requires "
                    "generator.sleep_level=1: the current weight source publishes "
                    "only the LM scope, while level 2 discards frozen "
                    "inference-only weights too; full-weight restore support is "
                    "required before enabling level 2"
                )
            if self.resources.generator_gpus < self.resources.trainer_gpus:
                raise ValueError(
                    "co-located rollout requires generator_gpus >= trainer_gpus "
                    "so the generator pool covers every planned device; got "
                    f"generator_gpus={self.resources.generator_gpus}, "
                    f"trainer_gpus={self.resources.trainer_gpus}"
                )
        if self.model.tp != 1:
            raise ValueError(
                "P2 requires model.tp=1: TP ranks replicate loss-metric values, "
                "but the current cross-rank manifest reduction covers the loss "
                "mesh only and has no TP deduplication"
            )
        if self.train.seq_len % self.algorithm.num_loss_chunks != 0:
            raise ValueError(
                "train.seq_len must be divisible by algorithm.num_loss_chunks "
                f"({self.train.seq_len} % {self.algorithm.num_loss_chunks} != 0)"
            )
        expected_batch = self.algorithm.group_size * self.algorithm.num_prompts_per_step
        rollout_budget = (
            self.rollout.max_prompt_tokens + self.rollout.max_response_tokens
        )
        if rollout_budget > self.train.seq_len:
            raise ValueError(
                "rollout.max_prompt_tokens + rollout.max_response_tokens must "
                f"fit train.seq_len ({rollout_budget} > {self.train.seq_len})"
            )
        server_context = self.generator.max_model_len or DEFAULT_SERVER_MAX_MODEL_LEN
        if rollout_budget > server_context:
            raise ValueError(
                "rollout.max_prompt_tokens + rollout.max_response_tokens must "
                "fit generator.max_model_len (or the runtime default "
                f"{DEFAULT_SERVER_MAX_MODEL_LEN}) ({rollout_budget} > {server_context})"
            )
        if self.generator.max_num_batched_tokens is not None:
            effective_num_seqs = self.generator.max_num_seqs
            if effective_num_seqs is None:
                effective_num_seqs = (
                    self.resources.max_concurrent_rollouts
                    + self.resources.generator_gpus
                    - 1
                ) // self.resources.generator_gpus
            if self.generator.max_num_batched_tokens < effective_num_seqs:
                raise ValueError(
                    "generator.max_num_batched_tokens must cover the effective "
                    f"per-replica max_num_seqs ({self.generator.max_num_batched_tokens} "
                    f"< {effective_num_seqs})"
                )
        if (
            self.rollout_test is not None
            and self.rollout_test.sample_count % self.algorithm.num_prompts_per_step != 0
        ):
            raise ValueError(
                "rollout_test.sample_count must be divisible by "
                "algorithm.num_prompts_per_step so every frozen-policy batch "
                "matches the runtime contract"
            )
        if (
            self.evaluation is not None
            and self.evaluation.sample_count % self.algorithm.num_prompts_per_step != 0
        ):
            raise ValueError(
                "evaluation.sample_count must be divisible by "
                "algorithm.num_prompts_per_step so every frozen-policy "
                "evaluation batch matches the freeze_step runtime contract"
            )
        if self.train.global_batch_size != expected_batch:
            raise ValueError(
                "train.global_batch_size must equal "
                "algorithm.group_size * algorithm.num_prompts_per_step "
                f"({self.train.global_batch_size} != "
                f"{self.algorithm.group_size} * {self.algorithm.num_prompts_per_step})"
            )
        rollout_groups = self.resources.max_concurrent_rollout_groups
        if rollout_groups > 1:
            # Concurrent groups multiply the sibling fan-out on the rollout
            # pool: max_concurrent_rollouts must cover group_size siblings per
            # inflight group, otherwise the vLLM max-num-seqs derivation
            # (max_concurrent_rollouts spread over the generator replicas)
            # would underprovision the sequences actually in flight.
            required_rollout_slots = self.algorithm.group_size * rollout_groups
            if self.resources.max_concurrent_rollouts < required_rollout_slots:
                raise ValueError(
                    "resources.max_concurrent_rollouts must cover the "
                    "concurrent group fan-out "
                    "(algorithm.group_size * max_concurrent_rollout_groups = "
                    f"{required_rollout_slots}); got "
                    f"{self.resources.max_concurrent_rollouts}"
                )
            if rollout_groups > self.algorithm.num_prompts_per_step:
                raise ValueError(
                    "max_concurrent_rollout_groups must not exceed "
                    "algorithm.num_prompts_per_step (extra concurrency is "
                    f"meaningless); got {rollout_groups} > "
                    f"{self.algorithm.num_prompts_per_step}"
                )
        last_nccl_port = self.weights.nccl_base_port + self.resources.generator_gpus - 1
        if last_nccl_port > 65535:
            raise ValueError(
                "weights.nccl_base_port plus generator_gpus exceeds the valid port range: "
                f"last replica port would be {last_nccl_port}"
            )
        http_port = urlsplit(self.generator.base_url).port
        if http_port is not None:
            last_http_port = http_port + self.resources.generator_gpus - 1
            if max(http_port, self.weights.nccl_base_port) <= min(last_http_port, last_nccl_port):
                raise ValueError(
                    "generator HTTP and NCCL replica port ranges overlap: "
                    f"HTTP={http_port}..{last_http_port}, "
                    f"NCCL={self.weights.nccl_base_port}..{last_nccl_port}"
                )
        if self.train.ckpt_interval != 1:
            raise ValueError(
                "P2 committed-barrier resume requires train.ckpt_interval=1; "
                f"got {self.train.ckpt_interval}"
            )
        if self.train.async_checkpoint != "disabled":
            raise ValueError(
                "P2 committed-barrier resume requires train.async_checkpoint='disabled'; "
                f"got {self.train.async_checkpoint!r}"
            )
        if self.stability.mode != "strict_native":
            raise ValueError(
                "RLTrainer currently supports stability.mode='strict_native' only; "
                "freeze_policy/replay_rollout remain explicit StabilityManager diagnostics, "
                f"got {self.stability.mode!r}"
            )
        if self.algorithm.kl_coef != 0:
            raise ValueError(
                "P2 production GRPOLoss has no KL term and requires algorithm.kl_coef=0; "
                f"got {self.algorithm.kl_coef}"
            )
        if self.algorithm.loss_reduction != "token_mean":
            raise ValueError(
                "P2 only supports loss_reduction='token_mean'; "
                f"got {self.algorithm.loss_reduction!r}"
            )
        if not (
            self.rollout.temperature == 1
            and self.rollout.top_p == 1
            and self.rollout.top_k == 0
        ):
            raise ValueError(
                "P2 requires controlled sampling "
                "(rollout.temperature=1, top_p=1, top_k=0); got "
                f"temperature={self.rollout.temperature}, "
                f"top_p={self.rollout.top_p}, top_k={self.rollout.top_k}"
            )
        if self.algorithm.expert_replay.enabled:
            if self.model.name != "kimi_k2_7/Kimi-VL-A3B":
                raise ValueError(
                    "algorithm.expert_replay currently supports only "
                    "model.name='kimi_k2_7/Kimi-VL-A3B'; the routed-expert "
                    f"artifact and router transform are pinned to that architecture, got {self.model.name!r}"
                )
            if not self.generator.enable_prefix_caching:
                raise ValueError(
                    "algorithm.expert_replay.enabled requires "
                    "generator.enable_prefix_caching=True: vLLM refuses to start "
                    "with --enable-return-routed-experts with prefix caching disabled"
                )
        sampling_mismatches = []
        if self.generator.temperature != self.rollout.temperature:
            sampling_mismatches.append(
                f"temperature (generator={self.generator.temperature}, "
                f"rollout={self.rollout.temperature})"
            )
        if self.generator.top_p != self.rollout.top_p:
            sampling_mismatches.append(
                f"top_p (generator={self.generator.top_p}, rollout={self.rollout.top_p})"
            )
        if self.generator.top_k != self.rollout.top_k:
            sampling_mismatches.append(
                f"top_k (generator={self.generator.top_k}, rollout={self.rollout.top_k})"
            )
        if self.generator.max_tokens != self.rollout.max_response_tokens:
            sampling_mismatches.append(
                f"max tokens (generator.max_tokens={self.generator.max_tokens}, "
                f"rollout.max_response_tokens={self.rollout.max_response_tokens})"
            )
        if self.generator.seed != self.rollout.seed:
            sampling_mismatches.append(
                f"seed (generator.seed={self.generator.seed}, rollout.seed={self.rollout.seed})"
            )
        if sampling_mismatches:
            raise ValueError(
                "generator and rollout sampling/token budgets must agree: "
                + ", ".join(sampling_mismatches)
            )
        if self.generator.policy_version != 0 or self.generator.expected_weight_version != "default":
            raise ValueError(
                "initial run must start at policy_version=0 with "
                "expected_weight_version='default'; got policy_version="
                f"{self.generator.policy_version}, expected_weight_version="
                f"{self.generator.expected_weight_version!r}"
            )
        if not self.environment.dataset:
            raise ValueError("environment.dataset must be a nonempty trusted import path")
        if not self.environment.rollout_fn:
            raise ValueError("environment.rollout_fn must be a nonempty trusted import path")
        if self.environment.max_turns != 1:
            raise ValueError(
                "P2 single-turn environment requires environment.max_turns=1; "
                f"got {self.environment.max_turns}"
            )
        if (
            self.environment.dataset_mode == "fixed_batch"
            and self.rollout_test is not None
            and self.rollout_test.sample_count != self.algorithm.num_prompts_per_step
        ):
            raise ValueError(
                "fixed_batch preflight must evaluate exactly the training batch: "
                "rollout_test.sample_count must equal algorithm.num_prompts_per_step "
                f"({self.algorithm.num_prompts_per_step}), got {self.rollout_test.sample_count}"
            )
        return self
