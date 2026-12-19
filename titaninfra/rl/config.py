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

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_serializer, model_validator

from titaninfra.config.diagnostics import TRAIN_OPTIONS, BlockMetricsConfig, DiagnosticsConfig, RolloutParityConfig
from titaninfra.config.message_mask import MessageMaskConfig
from titaninfra.config.model import ModelConfig
from titaninfra.config.train import TrainConfig
from titaninfra.rl.agent.config import CompactionConfig as BaseCompactionConfig
from titaninfra.rl.agent.config import PartialRolloutConfig
from titaninfra.rl.agent.policy_compactor import CompactionConfig
from titaninfra.rl.backends.vllm.config import (
    DEFAULT_SERVER_MAX_MODEL_LEN,
    VLLMConfig,
)
from titaninfra.rl.environments.function import FunctionEnvConfig
from titaninfra.rl.expert_replay import ExpertReplayConfig
from titaninfra.rl.gym.config import (
    IF_DATASET_PATH,
    IF_FACTORY_PATH,
    RL_GYM_DATASET_PATH,
    RL_GYM_FACTORY_PATH,
    IFGymConfig,
    RLGymConfig,
    normalize_trusted_path,
)

__all__ = [
    "ActorEnvironmentConfig",
    "CompositeRubricConfig",
    "CriticConfig",
    "DAPOConfig",
    "DrGRPOConfig",
    "GSPOConfig",
    "DiagnosticsConfig",
    "RolloutParityConfig",
    "EvaluationConfig",
    "ExpertReplayConfig",
    "GRPOConfig",
    "GroupTermConfig",
    "IFEnvironmentConfig",
    "RLConfig",
    "RLGymConfig",
    "RLGymEnvironmentConfig",
    "RendererConfig",
    "RewardTermConfig",
    "RolloutConfig",
    "RolloutTestConfig",
    "MessageEnvironmentConfig",
    "MonarchConfig",
    "AsyncConfig",
    "PipelinedConfig",
    "PPOConfig",
    "TISConfig",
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


class TISConfig(BaseModel):
    """Decoupled behavior-to-old truncated importance sampling."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cap: float = Field(default=2.0, gt=1, allow_inf_nan=False)
    replace_denominator: bool = Field(default=True, strict=True)
    sequence_mask: Literal["none", "geometric", "upper_only"] = "none"
    seq_low: float = Field(default=0.5, gt=0, lt=1, allow_inf_nan=False)
    seq_high: float = Field(default=2.0, gt=1, allow_inf_nan=False)
    mask_low: float | None = Field(default=None, strict=True, gt=0, lt=1, allow_inf_nan=False)
    mask_high: float | None = Field(default=None, strict=True, gt=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def _paired_mask_bounds(self) -> TISConfig:
        if (self.mask_low is None) != (self.mask_high is None):
            raise ValueError("mask_low and mask_high must be set together")
        return self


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
    tis: TISConfig | None = None
    expert_replay: ExpertReplayConfig = Field(default_factory=ExpertReplayConfig)
    """MoE routed-expert capture/replay switch (R3); the default keeps the
    legacy behavior with no server flag and no response-field parsing."""
    off_policy_correction: Literal["ppo_clip"] | None = None
    """Explicit declaration of the correction applied to aged (off-policy)
    batches. ``"ppo_clip"`` names the PPO ratio/clip already implemented by
    the shared clipped objective — it adds no new loss term and changes no
    math. ``None`` (the default) keeps the legacy strictly on-policy recipe.
    The root :class:`RLConfig` requires the declaration when the schedule
    admits age-1 batches (:class:`PipelinedConfig` ``max_policy_age=1``)."""

    @field_validator("clip_epsilon", "kl_coef", "advantage_epsilon", mode="before")
    @classmethod
    def _reject_bool_for_floats(cls, value: Any) -> Any:
        # lax coercion would silently turn True into 1.0; numeric algorithm
        # fields must be actual numbers.
        if isinstance(value, bool):
            raise ValueError(f"value must be a number, not a boolean: {value!r}")
        return value


class _OnPolicyGroupConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    group_size: int = Field(ge=2)
    num_prompts_per_step: int = Field(ge=1)
    kl_coef: float = Field(default=0.0, ge=0, le=0)
    tis: None = None
    off_policy_correction: None = None
    expert_replay: ExpertReplayConfig = Field(default_factory=ExpertReplayConfig)

    @model_validator(mode="after")
    def _reject_replay(self):
        if self.expert_replay.enabled:
            raise ValueError("expert_replay (R3) is unverified for this objective")
        return self


class DrGRPOConfig(_OnPolicyGroupConfig):
    """Centered rewards and a fixed token budget per scheduled response."""

    name: Literal["dr_grpo"] = "dr_grpo"
    token_normalizer: int = Field(ge=1)
    clip_epsilon: float = Field(default=0.2, gt=0, lt=1)
    normalize_advantage: Literal[False] = False
    loss_reduction: Literal["constant"] = "constant"
    num_loss_chunks: int = Field(default=1, ge=1)


class GSPOConfig(_OnPolicyGroupConfig):
    """Clip one geometric-mean ratio per complete packed response."""

    name: Literal["gspo"] = "gspo"
    clip_epsilon: float = Field(default=3e-4, gt=0, lt=1)
    normalize_advantage: Literal[True] = True
    advantage_epsilon: float = Field(default=1e-6, gt=0)
    loss_reduction: Literal["sequence_mean", "token_mean"] = "sequence_mean"
    num_loss_chunks: int = 1

    @field_validator("num_loss_chunks")
    @classmethod
    def _require_complete_responses(cls, value: int) -> int:
        if value != 1:
            raise ValueError("GSPO requires num_loss_chunks=1: clipping needs complete responses before backward")
        return value


class DAPOConfig(BaseModel):
    """Token-mean Clip-Higher with GRPO group advantages."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    name: Literal["dapo"]
    group_size: int = Field(ge=2)
    num_prompts_per_step: int = Field(ge=1)
    num_loss_chunks: int = Field(default=1, ge=1)
    ratio_clip_low: float = Field(default=0.20, gt=0, lt=1)
    ratio_clip_high: float = Field(default=0.28, gt=0, lt=1)
    normalize_advantage: bool = True
    advantage_epsilon: float = Field(default=1e-6, gt=0)
    loss_reduction: Literal["token_mean"] = "token_mean"
    kl_coef: float = Field(default=0.0, ge=0, le=0)
    tis: TISConfig | None = None
    expert_replay: ExpertReplayConfig = Field(default_factory=ExpertReplayConfig)
    off_policy_correction: Literal["ppo_clip"] | None = None

    @model_validator(mode="after")
    def _validate_clip_bounds(self) -> DAPOConfig:
        if self.ratio_clip_low > self.ratio_clip_high:
            raise ValueError("ratio_clip_low must not exceed ratio_clip_high")
        return self


class CriticConfig(BaseModel):
    """Typed value-critic hyperparameters for actor-critic PPO.

    The critic is a shared-backbone value head trained with GAE targets; this
    config is the single source for its estimator and loss knobs and is
    model-agnostic (no model names, layer counts or architecture switches).
    ``gae_gamma``/``gae_lambda`` admit both unit-interval endpoints
    (gamma=0 bandit, lambda=0 TD(0), lambda=1 Monte Carlo are real estimator
    choices). ``value_coef`` must be positive — a zero coefficient would
    leave the value head untrained while still paying for it.
    ``value_clip_eps`` is optional value clipping (``None`` keeps the
    unclipped value loss); ``lr_multiplier`` optionally scales the value
    head's learning rate relative to the actor's. ``value_loss_reduction``
    and ``value_head_init`` are pinned literals: token-mean reduction and
    zero-initialized head are the only supported selections.

    Integer/boolean strictness is stronger than :class:`GRPOConfig`: every
    numeric field is ``strict=True`` (strings and booleans are never
    lax-coerced into estimator knobs; plain ints stay admissible numbers)
    and every float is finite.

    The critic arm is admitted only with ``advantage_estimator="gae"`` on
    :class:`PPOConfig`; the root :class:`RLConfig` rejects it in combination
    with the pipelined schedule and PP/CP/TP > 1 or MTP model configs. R3
    expert replay composes with the critic arm since Task 5: the combined
    engine's value pre-pass replays the identical routed experts as the
    training forward, with the two phases' observations reported separately.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    gae_gamma: float = Field(strict=True, ge=0, le=1, allow_inf_nan=False)
    gae_lambda: float = Field(strict=True, ge=0, le=1, allow_inf_nan=False)
    value_coef: float = Field(strict=True, gt=0, allow_inf_nan=False)
    value_clip_eps: float | None = Field(default=None, strict=True, gt=0, allow_inf_nan=False)
    """Optional value clipping range around the behavior values; ``None``
    (the default) keeps the unclipped masked value loss."""
    value_loss_reduction: Literal["token_mean"] = "token_mean"
    value_head_init: Literal["zeros"] = "zeros"
    lr_multiplier: float | None = Field(default=None, strict=True, gt=0, allow_inf_nan=False)
    """Optional value-head learning-rate multiplier; ``None`` (the default)
    shares the actor's learning rate."""


class PPOConfig(BaseModel):
    """Hyperparameters for PPO training (critic-free default, actor-critic opt-in).

    ``name`` discriminates the algorithm union arm ("ppo" ->
    ``(PPOConfig, batch_advantages)``). The default ``advantage_estimator``
    is ``"batch_mean"``: one global baseline over the whole pre-DP train
    batch — a population mean plus, when ``normalize_advantage`` is set, a
    population standard-deviation normalization. It is not GRPO's per-group
    mean and not RLOO's leave-one-out baseline, and the default arm
    introduces no value model, GAE or value loss (no KL reference policy on
    either arm).

    ``advantage_estimator="gae"`` is the actor-critic arm and requires an
    explicit immutable :class:`CriticConfig`; the reverse pairing is equally
    loud — a ``critic`` on the ``batch_mean`` arm is a configuration error,
    never a silently ignored field. Token-level GAE targets, the value loss
    and value clipping live behind that pairing; the root :class:`RLConfig`
    rejects the critic arm with pipelined schedules and PP/CP/TP > 1 or MTP
    model configs (R3 expert replay composes with it since Task 5 — see
    :class:`CriticConfig`).

    The remaining fields carry the same meaning and strictness as
    :class:`GRPOConfig` (strict integers, no bool-as-number coercion), except
    ``group_size``, which admits 1: a singleton group carries no group-local
    variance, but the batch-level baseline still yields a learning signal.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Literal["ppo"] = "ppo"
    advantage_estimator: Literal["batch_mean", "gae"] = "batch_mean"
    critic: CriticConfig | None = None
    """Typed critic knobs; required with ``advantage_estimator="gae"`` and
    forbidden with the default ``"batch_mean"`` arm (the pairing validator
    rejects both missing-pair directions)."""
    group_size: int = Field(strict=True, ge=1)
    num_prompts_per_step: int = Field(strict=True, ge=1)
    clip_epsilon: float = Field(gt=0)
    kl_coef: float = Field(ge=0)
    normalize_advantage: bool
    advantage_epsilon: float = Field(gt=0)
    loss_reduction: Literal["token_mean", "sequence_mean"] = "sequence_mean"
    num_loss_chunks: int = Field(default=1, strict=True, ge=1)
    """Sequence chunks for lm_head + loss; 1 keeps unchunked full logits."""
    tis: TISConfig | None = None
    expert_replay: ExpertReplayConfig = Field(default_factory=ExpertReplayConfig)
    """MoE routed-expert capture/replay switch (R3); the default keeps the
    legacy behavior with no server flag and no response-field parsing."""
    off_policy_correction: Literal["ppo_clip"] | None = None
    """Explicit declaration of the correction applied to aged (off-policy)
    batches. ``"ppo_clip"`` names the PPO ratio/clip already implemented by
    the shared clipped objective — it adds no new loss term and changes no
    math. ``None`` (the default) keeps the legacy strictly on-policy recipe.
    The root :class:`RLConfig` requires the declaration when the schedule
    admits age-1 batches (:class:`PipelinedConfig` ``max_policy_age=1``)."""

    @field_validator("clip_epsilon", "kl_coef", "advantage_epsilon", mode="before")
    @classmethod
    def _reject_bool_for_floats(cls, value: Any) -> Any:
        # lax coercion would silently turn True into 1.0; numeric algorithm
        # fields must be actual numbers.
        if isinstance(value, bool):
            raise ValueError(f"value must be a number, not a boolean: {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_critic_pairing(self) -> PPOConfig:
        if self.advantage_estimator == "gae" and self.critic is None:
            raise ValueError(
                "advantage_estimator='gae' is the actor-critic arm and "
                "requires an explicit critic=CriticConfig(...); token-level "
                "GAE has no default estimator knobs"
            )
        if self.advantage_estimator == "batch_mean" and self.critic is not None:
            raise ValueError(
                "critic is only valid with advantage_estimator='gae'; the "
                "default 'batch_mean' arm is critic-free and would silently "
                "ignore the value model"
            )
        return self


class RolloutConfig(BaseModel):
    """Sampling parameters and token/turn budgets for behavior rollouts.

    P2 only supports the controlled sampling point ``temperature=1``,
    ``top_p=1``, ``top_k=0`` with ``processed_logprobs``; the root
    :class:`RLConfig` enforces that exact point so processed behavior
    logprobs stay synonymous with canonical raw logprobs.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    message_mask: MessageMaskConfig | None = None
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
    """Overall budget for one :class:`~titaninfra.rl.runtime.monarch.MonarchRuntime`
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

    family: Literal["kimi_vl", "inkling2_loop"] = "kimi_vl"
    reasoning_effort: float | None = Field(default=None, ge=0, le=0.99, exclude_if=lambda value: value is None)
    system_instruction: str | None = Field(default=None, exclude_if=lambda value: value is None)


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
    seed: int | None = Field(default=None, strict=True, ge=0)
    """Pair common random numbers by (seed, sample_id, sibling_index).

    Excludes policy_version and request order. Requires generator.seed for
    deterministic per-request sampling. None keeps legacy sampling.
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
        value = normalize_trusted_path(value)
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
    """Named schedule plans, independent of device placement.

    ``STATIC_DISJOINT`` and ``COLOCATED_SLEEP`` are the synchronous
    transaction plans a :class:`SyncConfig` may carry. ``PIPELINED`` is the
    on-policy pipeline and is only valid on :class:`PipelinedConfig`: the
    root :class:`RLConfig` rejects a :class:`SyncConfig` carrying it, so the
    pipeline is always selected by config type, never by a truthy string.
    """

    STATIC_DISJOINT = "static_disjoint"
    COLOCATED_SLEEP = "colocated_sleep"
    PIPELINED = "pipelined"


class SyncConfig(BaseModel):
    """Strictly synchronous schedule marker.

    P2 runs rollout, update and weight swap strictly in sequence; the bounded
    asynchronous knobs (window, max policy age, stale policy, pending
    snapshots) only enter through the typed :class:`PipelinedConfig` schedule,
    never through this sync marker. The infrastructure knobs are the
    empty-step budget and the zero-variance warning threshold. The budget
    bounds consecutive COMMITTED steps with
    ``optimizer_updated=False`` while waiting for real optimizer updates; the
    warning threshold makes a saturated or insufficiently varied dataset visible
    without changing update accounting. Both must be strictly positive.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: ScheduleMode = ScheduleMode.STATIC_DISJOINT
    """Select the phase plan; device placement remains a resource concern.
    ``PIPELINED`` is not a sync plan: the root :class:`RLConfig` rejects it
    here and requires :class:`PipelinedConfig` instead."""
    max_consecutive_empty_steps: int = Field(default=8, strict=True, ge=1)
    zero_variance_warning_threshold: int = Field(default=4, strict=True, ge=1)
    """Consecutive zero-variance streak length that emits a warning."""


class AsyncConfig(BaseModel):
    """Bounded FIFO generation with the disjoint synchronous weight transaction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_size: int = Field(default=2, strict=True, ge=1)
    max_policy_age: int = Field(default=1, strict=True, ge=0)
    stale_policy: Literal["wait", "drop", "correct"] = "wait"
    max_consecutive_empty_steps: int = Field(default=8, strict=True, ge=1)

    @property
    def effective_window(self) -> int:
        if self.stale_policy == "wait":
            return min(self.window_size, self.max_policy_age + 1)
        return self.window_size

    def validate_algorithm(self, algorithm: GRPOConfig | PPOConfig | DAPOConfig | DrGRPOConfig | GSPOConfig) -> None:
        if (
            self.stale_policy == "correct"
            and algorithm.off_policy_correction is None
            and getattr(algorithm, "tis", None) is None
        ):
            raise ValueError("stale_policy='correct' requires algorithm.off_policy_correction or algorithm.tis")


class PipelinedConfig(BaseModel):
    """On-policy pipeline schedule marker (bounded policy age 0 or 1).

    Age 0 (the default) is the P3a schedule: the pipeline prepares the next
    step's rollouts under the committed policy while the previous step's DCP
    checkpoint save is still in flight, so ``overlap`` stays ``"dcp_save"``.
    Age 1 is the bounded off-policy extension: exactly one lookahead batch
    may roll out under the previous policy version while the current batch
    trains, so ``overlap`` must be ``"train"`` and the root
    :class:`RLConfig` additionally requires
    ``algorithm.off_policy_correction="ppo_clip"`` — an explicit declaration
    of the already-used PPO ratio/clip, never a new loss. The age/overlap
    pairing is pinned on this model (age 0 ↔ ``dcp_save``, age 1 ↔
    ``train``): any other combination fails at construction. Ages above 1
    are not admitted.

    ``max_policy_age`` is strictly the integer 0 or 1 — pydantic's lax
    ``Literal`` would coerce ``False``/``0.0``/``1.0``, so a before-validator
    rejects booleans, floats, strings and ``None`` as configuration errors,
    never age spellings. The infrastructure knobs are the same empty-step
    budget and zero-variance warning threshold as :class:`SyncConfig`, so
    facade budget reads stay schedule-agnostic.

    Both ages support expert replay. The root :class:`RLConfig` rejects
    colocated generators and periodic evaluation at age one.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal[ScheduleMode.PIPELINED] = ScheduleMode.PIPELINED
    """Pinned schedule selector; the pipeline is chosen by config type."""
    max_policy_age: Literal[0, 1] = 0
    """Oldest admitted policy age. Strictly the integer 0 or 1: booleans,
    floats, strings and ``None`` are rejected by the before-validator —
    they are configuration errors, never age spellings."""
    overlap: Literal["dcp_save", "train"] = "dcp_save"
    """The overlapped work: ``dcp_save`` (age 0, the P3a schedule) or
    ``train`` (age 1, one lookahead rollout under the previous version)."""
    max_consecutive_empty_steps: int = Field(default=8, strict=True, ge=1)
    zero_variance_warning_threshold: int = Field(default=4, strict=True, ge=1)
    """Consecutive zero-variance streak length that emits a warning."""

    @field_validator("max_policy_age", mode="before")
    @classmethod
    def _validate_max_policy_age(cls, value: Any) -> Any:
        # bool first: False == 0 and True == 1, but a boolean is never a
        # policy age; floats/strings/None are rejected for the same reason.
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"max_policy_age must be the integer 0 or 1, got {value!r}")
        if value not in (0, 1):
            raise ValueError(f"max_policy_age must be 0 or 1, got {value}")
        return value

    @model_validator(mode="after")
    def _validate_age_overlap_pairing(self) -> PipelinedConfig:
        if self.max_policy_age == 0 and self.overlap != "dcp_save":
            raise ValueError(
                "max_policy_age=0 (strictly on-policy) overlaps only the DCP "
                f"checkpoint save: overlap must be 'dcp_save', got {self.overlap!r}"
            )
        if self.max_policy_age == 1 and self.overlap != "train":
            raise ValueError(
                "max_policy_age=1 rolls one lookahead batch out under the "
                "previous policy version while the current batch trains: "
                f"overlap must be 'train', got {self.overlap!r}"
            )
        return self


class StabilityConfig(BaseModel):
    """Consistency gate thresholds; the recipe must state them explicitly."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["strict_native", "freeze_policy", "replay_rollout"] = "strict_native"
    max_abs_logprob_diff: float = Field(ge=0, allow_inf_nan=False)
    max_k3_kl: float = Field(ge=0, allow_inf_nan=False)


class VLLMWeightConfig(BaseModel):
    """Official vLLM weight-transfer data-plane selection.

    Dense NCCL remains the default; sparse checkpoint patches are opt-in.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Literal["nccl", "sparse_nccl"] = "nccl"
    verification_mode: Literal["full", "sampled"] = "full"
    full_verify_interval: int = Field(default=20, ge=1)
    sparse_cpu_offload: bool = Field(default=True, strict=True)
    """Keep sparse BF16 snapshots on pinned CPU for CUDA masters, else on the master device when disabled."""
    transfer_dtype: Literal["bfloat16"] = "bfloat16"
    nccl_base_port: int = Field(default=29500, ge=1, le=65535, strict=True)
    """Base rendezvous port; replica ``i`` uses ``nccl_base_port + i``."""


class FunctionRubricConfig(BaseModel):
    """Trusted reward function given as an explicit import path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fn: str = Field(min_length=1)

    @field_validator("fn", mode="before")
    @classmethod
    def _normalize_gym_fn_path(cls, value: Any) -> Any:
        # Legacy titaninfra.rl.{rl_gym,if_gym} reward paths in historical
        # recipes normalize to the canonical titaninfra.rl.gym home.
        return normalize_trusted_path(value)


class RewardTermConfig(BaseModel):
    """One per-sibling reward term: a trusted function and its explicit weight.

    ``fn`` is a trusted ``"module:attr"`` import path resolved on the rollout
    worker. ``weight`` is a required finite positive number; the composite
    normalization (``weight_sum``) never invents a default weight.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    fn: str = Field(min_length=1)
    weight: float = Field(..., gt=0, allow_inf_nan=False)

    @field_validator("fn")
    @classmethod
    def _validate_fn_path(cls, value: str) -> str:
        value = normalize_trusted_path(value)
        if not _TRUSTED_IMPORT_PATH.fullmatch(value):
            raise ValueError(
                f"reward term fn must be a trusted 'module:attr' import path, got {value!r}"
            )
        return value


class GroupTermConfig(BaseModel):
    """The group-level reward term: a trusted function and its explicit weight.

    The function scores the whole sibling group at once and returns one
    output per rollout — a reward exactly for the scoreable siblings and
    ``None`` for the rest.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    fn: str = Field(min_length=1)
    weight: float = Field(..., gt=0, allow_inf_nan=False)

    @field_validator("fn")
    @classmethod
    def _validate_fn_path(cls, value: str) -> str:
        value = normalize_trusted_path(value)
        if not _TRUSTED_IMPORT_PATH.fullmatch(value):
            raise ValueError(
                f"group term fn must be a trusted 'module:attr' import path, got {value!r}"
            )
        return value


class CompositeRubricConfig(BaseModel):
    """Weighted composition of per-sibling reward terms and one group term.

    ``normalize="weight_sum"`` is a required explicit selection: every
    weight is divided by the total weight sum, and at least one per-sibling
    term or the group term must be present. The group fn must differ from
    every term fn: a shared path would silently overwrite the term's weight
    in the merged evidence and leave the joint weights summing below 1.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    terms: tuple[RewardTermConfig, ...] = ()
    group: GroupTermConfig | None = None
    normalize: Literal["weight_sum"]

    @model_validator(mode="after")
    def _validate_nonempty(self) -> CompositeRubricConfig:
        if not self.terms and self.group is None:
            raise ValueError("composite rubric requires at least one term or group")
        return self

    @model_validator(mode="after")
    def _validate_group_fn_distinct_from_terms(self) -> CompositeRubricConfig:
        if self.group is not None and self.group.fn in {term.fn for term in self.terms}:
            raise ValueError(
                "composite rubric group fn must differ from every term fn, "
                f"got duplicate {self.group.fn!r}"
            )
        return self


class MessageEnvironmentConfig(FunctionEnvConfig):
    """Typed recipe for the bounded multi-turn message environment.

    ``factory`` is a trusted ``"module:attr"`` import path resolved on the
    rollout worker; it must return a fresh ``MessageEnv`` per sibling. The
    message branch drives ``run_message_rollout`` and never reads
    ``rollout_fn`` — the inherited field must stay unset, and an explicit
    non-``None`` value is a loud configuration error, not a silent ignore —
    while ``dataset``/``dataset_mode``/``dataset_kwargs``/``timeout_seconds``
    keep feeding the shared dataset, preflight and evaluation iterators.
    ``max_turns`` is a strict integer in ``[1, 8]`` (default 2; bool, float,
    string, zero, negative and larger values fail validation) and
    ``max_context_tokens`` is a required strict per-sibling context budget
    validated against the rollout budgets and the training/server context by
    the root :class:`RLConfig`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    factory: str
    require_session_score: bool = False
    max_turns: int = Field(default=2, strict=True, ge=1, le=8)
    max_context_tokens: int = Field(..., ge=1, strict=True)
    compaction: CompactionConfig | None = None
    partial_rollout: PartialRolloutConfig = PartialRolloutConfig()
    turn_ledger: str | None = Field(default=None, min_length=1, description='Run-scoped shared SQLite path')

    @field_validator("compaction", mode="before")
    @classmethod
    def _upcast_base_compaction(cls, value: Any) -> Any:
        if isinstance(value, BaseCompactionConfig) and not isinstance(value, CompactionConfig):
            return CompactionConfig(**value.model_dump())
        return value

    @model_validator(mode="after")
    def _check_compaction(self) -> MessageEnvironmentConfig:
        if self.compaction is not None:
            self.compaction.check_budget(self.max_turns, self.max_context_tokens)
        return self

    @field_validator("factory", mode="before")
    @classmethod
    def _normalize_gym_factory_path(cls, value: Any) -> Any:
        # Legacy titaninfra.rl.{rl_gym,if_gym} factory paths in historical
        # recipes normalize to the canonical titaninfra.rl.gym factories
        # before the trusted-path (or pinned Literal) validation runs.
        return normalize_trusted_path(value)

    @field_validator("factory")
    @classmethod
    def _validate_factory_path(cls, value: str) -> str:
        if not _TRUSTED_IMPORT_PATH.fullmatch(value):
            raise ValueError(
                "environment.factory must be a trusted 'module:attr' import "
                f"path, got {value!r}"
            )
        return value

    @field_validator("rollout_fn")
    @classmethod
    def _reject_rollout_fn(cls, value: str | None) -> str | None:
        # The message branch drives run_message_rollout through ``factory``
        # and never reads ``rollout_fn``; an explicit value would be silently
        # ignored, so the config fails loud and points at the factory instead.
        if value is not None:
            raise ValueError(
                "message environment uses environment.factory and ignores "
                f"rollout_fn, got rollout_fn={value!r}; remove it or use "
                "FunctionEnvConfig"
            )
        return value


class ActorEnvironmentConfig(MessageEnvironmentConfig):
    """Message environment executed on independently scheduled CPU actors.

    The explicit opt-in arm for the CPU environment actor: every field and
    every context-budget invariant of :class:`MessageEnvironmentConfig`
    applies unchanged, and the sessions run on a dedicated CPU proc mesh
    instead of inside the rollout worker. R3 expert replay composes with
    this arm exactly like the inline message arm (per-turn captures stitch
    into one continuous routing array). ``workers`` is a
    required strict positive integer (``Field(strict=True, ge=1)``): the key
    keeps the arms disjoint under dict validation — an inline dump never
    carries it and cannot validate as actor, while an actor dump carries it
    and the extra-forbidden inline classes reject it — and it bounds the
    dedicated environment mesh. Strictness is explicit: pydantic's lax int
    coercion would silently accept ``True``/``1.0``/``"1"``, so only actual
    integers are admitted. The project RLGym dataset/factory paths are
    admitted on this arm exactly like any other trusted message environment:
    the gym ``MessageEnv`` runs behind the environment-actor session service
    unchanged, and the root :class:`RLConfig` enforces the RLGym derived
    invariants (canonical ``dataset_kwargs``, ``gym.size ==
    algorithm.num_prompts_per_step``) here just as on the typed arm.
    """

    workers: int = Field(strict=True, ge=1)


class RLGymEnvironmentConfig(MessageEnvironmentConfig):
    """Fixed-batch project-owned tasks with one serialized generation config."""

    dataset: Literal[RL_GYM_DATASET_PATH] = RL_GYM_DATASET_PATH
    factory: Literal[RL_GYM_FACTORY_PATH] = RL_GYM_FACTORY_PATH
    dataset_mode: Literal["fixed_batch"] = "fixed_batch"
    gym: RLGymConfig = Field(default_factory=RLGymConfig)

    @model_validator(mode="before")
    @classmethod
    def _serialize_gym_dataset_kwargs(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        gym = RLGymConfig.model_validate(data.get("gym", {}))
        serialized = gym.model_dump(mode="json")
        dataset_kwargs = data.get("dataset_kwargs")
        if dataset_kwargs is not None and dataset_kwargs != serialized:
            raise ValueError(
                "environment.dataset_kwargs is derived from environment.gym; "
                "do not provide a conflicting second task configuration"
            )
        data["dataset_kwargs"] = serialized
        return data


class IFEnvironmentConfig(MessageEnvironmentConfig):
    """Fixed-batch instruction-following gym with one serialized task config.

    ``dataset``/``factory`` are pinned to the trusted ``titaninfra.rl.gym``
    import paths and ``dataset_mode`` to ``fixed_batch``. Both ``dataset_kwargs`` and
    ``max_turns`` are derived from ``gym`` — the serialized ``IFGymConfig`` is
    the sole dataset-kwargs source and the source selection pins the turn
    budget (1 for single-turn sources, 3 for multi-turn sources) — so an
    explicit conflicting ``dataset_kwargs`` or ``max_turns`` is a loud
    configuration error, never a silently ignored second source of truth.
    The root :class:`RLConfig` additionally requires
    ``gym.size == algorithm.num_prompts_per_step``.
    """

    dataset: Literal[IF_DATASET_PATH] = IF_DATASET_PATH
    factory: Literal[IF_FACTORY_PATH] = IF_FACTORY_PATH
    dataset_mode: Literal["fixed_batch"] = "fixed_batch"
    gym: IFGymConfig = Field(default_factory=IFGymConfig)

    @model_validator(mode="before")
    @classmethod
    def _derive_gym_fields(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        gym = IFGymConfig.model_validate(data.get("gym", {}))
        serialized = gym.model_dump(mode="json")
        dataset_kwargs = data.get("dataset_kwargs")
        if dataset_kwargs is not None and dataset_kwargs != serialized:
            raise ValueError(
                "environment.dataset_kwargs is derived from environment.gym; "
                "do not provide a conflicting second task configuration"
            )
        data["dataset_kwargs"] = serialized
        derived_turns = gym.max_turns
        max_turns = data.get("max_turns")
        if max_turns is not None and max_turns != derived_turns:
            raise ValueError(
                "environment.max_turns is derived from environment.gym.source "
                f"({gym.source!r} requires {derived_turns} turns); got a "
                f"conflicting explicit max_turns={max_turns!r}"
            )
        data["max_turns"] = derived_turns
        return data


class RLConfig(BaseModel):
    """Root public recipe for P2 synchronous RL.

    The existing :class:`ModelConfig` and :class:`TrainConfig` instances are
    nested unchanged — the exact same objects are shared, with no
    ``RLModelConfig``/``RLTrainConfig`` copies and no field translation.
    ``renderer`` records the native family-template selection independently
    of the RL algorithm; its concrete value is included in resolved configs.
    ``environment`` admits the single-turn :class:`FunctionEnvConfig`
    (trusted ``rollout_fn``, ``max_turns=1``), the bounded multi-turn
    :class:`MessageEnvironmentConfig` (trusted ``factory`` producing a fresh
    ``MessageEnv`` per sibling, ``max_turns`` a strict integer in ``[1, 8]``
    defaulting to 2, and a strict ``max_context_tokens`` budget), the
    fixed-batch
    :class:`RLGymEnvironmentConfig` (project-owned gym tasks with pinned
    dataset/factory import paths, ``dataset_mode="fixed_batch"``, the
    serialized ``gym`` as the sole ``dataset_kwargs`` source and
    ``gym.size == algorithm.num_prompts_per_step``; the same RLGym
    invariants are enforced at the root whenever the pinned RLGym
    dataset/factory paths appear, whichever union arm the payload resolved
    to, so a hand-written message/actor payload cannot bypass them), the
    fixed-batch
    :class:`IFEnvironmentConfig` (instruction-following gym tasks with pinned
    dataset/factory import paths, ``dataset_mode="fixed_batch"``, the
    serialized ``gym`` as the sole ``dataset_kwargs`` source, ``max_turns``
    derived from ``gym.source`` and ``gym.size ==
    algorithm.num_prompts_per_step``; the same IF invariants are enforced at
    the root whenever the pinned IF dataset/factory paths appear, whichever
    union arm the payload resolved to, so a hand-written message/actor
    payload cannot bypass them) or the CPU-actor
    :class:`ActorEnvironmentConfig` (a bounded multi-turn message environment
    with a required ``workers >= 1`` opt-in whose sessions run on a dedicated
    CPU actor mesh; the pinned RLGym paths are admitted here under the same
    root invariants, so the gym ``MessageEnv`` runs behind the environment
    actor unchanged); the recipe validator applies each branch's
    rollout-budget and compatibility rules.
    ``evaluation`` and ``diagnostics`` default to ``None`` /
    :class:`DiagnosticsConfig` respectively, so legacy recipes need no new
    fields and resolve to the legacy behavior (no periodic evaluation, no
    raw rollout JSONL).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: ModelConfig
    train: TrainConfig
    renderer: RendererConfig = Field(default_factory=RendererConfig)
    algorithm: GRPOConfig | PPOConfig | DAPOConfig | DrGRPOConfig | GSPOConfig
    environment: (
        FunctionEnvConfig
        | RLGymEnvironmentConfig
        | IFEnvironmentConfig
        | MessageEnvironmentConfig
        | ActorEnvironmentConfig
    )
    rubric: FunctionRubricConfig | CompositeRubricConfig
    rollout: RolloutConfig
    resources: MonarchConfig
    generator: VLLMConfig
    weights: VLLMWeightConfig
    schedule: SyncConfig | PipelinedConfig | AsyncConfig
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

    @property
    def physical_schedule(self) -> ScheduleMode:
        """Weight-swap phases shared by validation and runtime provisioning."""
        if isinstance(self.schedule, SyncConfig):
            return self.schedule.mode
        if self.resources.colocate_generators:
            return ScheduleMode.COLOCATED_SLEEP
        return ScheduleMode.STATIC_DISJOINT

    @model_serializer(mode="wrap")
    def _serialize_recipe(self, handler):
        values = handler(self)
        if "train" in values:
            values["train"].pop("diagnostics", None)
        return values

    def model_copy(self, *, update=None, deep=False):
        if not update or not (update.keys() & {"diagnostics", "train"}):
            return super().model_copy(update=update, deep=deep)
        values = {key: getattr(self, key) for key in self.model_fields_set}
        if "diagnostics" in update and "train" not in update:
            incoming = DiagnosticsConfig.model_validate(update["diagnostics"])
            if "resources" in incoming.model_fields_set:
                values["train"] = self.train.model_copy(update={"diagnostics": DiagnosticsConfig()})
        result = type(self).model_validate(values | update)
        return result.model_copy(deep=True) if deep else result

    @model_validator(mode="after")
    def _validate_recipe(self) -> RLConfig:
        inner = self.train.diagnostics
        outer = self.diagnostics
        defaults = DiagnosticsConfig()
        for diag in (inner, outer):
            for key in TRAIN_OPTIONS:
                if getattr(diag,key) != getattr(defaults,key):
                    raise ValueError(f"unsupported RL diagnostics: {key}")
        if "resources" in outer.model_fields_set:
            if "resources" in inner.model_fields_set and outer.resources != inner.resources:
                raise ValueError("conflicting diagnostics.resources")
            if outer.resources != inner.resources:
                object.__setattr__(self,"train",self.train.model_copy(update={"diagnostics":inner.model_copy(update={"resources":outer.resources})}))
        if isinstance(outer.block_metrics,BlockMetricsConfig):
            if not (outer.block_metrics.loss and outer.block_metrics.token_counts):
                raise ValueError("RL supports only boolean block_metrics")
            outer=outer.model_copy(update={"block_metrics":outer.block_metrics.enabled})
        if "block_metrics" in inner.model_fields_set and self.train.block_metrics.enabled:
            raise ValueError("set RL block_metrics on RLConfig.diagnostics")
        if "resources" in inner.model_fields_set or "resources" in outer.model_fields_set:
            outer = outer.model_copy(update={"resources": self.train.logging.resources})
            self.__pydantic_fields_set__.add("diagnostics")
        object.__setattr__(self, "diagnostics", outer)
        if self.model.family == "inkling2_loop" or self.renderer.family == "inkling2_loop":
            if self.model.name != "inkling2_loop/Mini" or self.renderer.family != "inkling2_loop":
                raise ValueError("inkling2_loop/Mini requires the inkling2_loop renderer")
            if (self.model.tp, self.model.cp, self.model.pp) != (1, 1, 1) or self.model.ep_backend != "standard":
                raise ValueError("inkling2_loop requires tp=cp=pp=1 and standard EP")
            if (not isinstance(self.schedule, SyncConfig) or not isinstance(self.algorithm, GRPOConfig)
                    or self.algorithm.expert_replay.enabled or self.weights.backend != "nccl"):
                raise ValueError("inkling2_loop requires synchronous GRPO with NCCL and no expert replay")
            if self.generator.image_inputs:
                raise ValueError("inkling2_loop image_inputs requires verified vLLM content_parts and weight sync")
        if self.generator.image_inputs and (
            self.model.name != 'kimi_k2_7/Kimi-VL-A3B'
            or not isinstance(self.environment, MessageEnvironmentConfig)
            or self.environment.compaction is not None
            or not isinstance(self.algorithm, GRPOConfig)
            or self.algorithm.expert_replay.enabled
            or self.model.cp > 1
        ):
            raise ValueError('image_inputs requires Kimi-VL message GRPO with cp=1, no compaction and no expert replay')
        if isinstance(self.schedule, AsyncConfig):
            if self.resources.colocate_generators or self.physical_schedule is ScheduleMode.COLOCATED_SLEEP:
                raise ValueError(
                    "AsyncConfig requires resources.colocate_generators=False; colocated_sleep unsupported"
                )
            if self.model.pp > 1:
                raise ValueError("AsyncConfig requires model.pp=1")
            self.schedule.validate_algorithm(self.algorithm)
        if self.algorithm.tis is not None:
            if isinstance(self.algorithm, PPOConfig) and self.algorithm.advantage_estimator == "gae":
                raise ValueError("algorithm.tis conflicts with algorithm.advantage_estimator='gae'")
            if getattr(self.model, "num_mtp_layers", 0) or getattr(self.model, "mtp_layers", None):
                raise ValueError("algorithm.tis requires model.num_mtp_layers=0 and empty model.mtp_layers")
            for axis in ("pp", "cp", "tp"):
                if getattr(self.model, axis) > 1:
                    raise ValueError(f"algorithm.tis requires model.{axis}=1")
            async_correct = (
                isinstance(self.schedule, AsyncConfig) and self.schedule.stale_policy == "correct"
            )
            if not async_correct and getattr(self.schedule, "max_policy_age", 0) > 1:
                raise ValueError(
                    "algorithm.tis requires schedule.max_policy_age <= 1 unless "
                    "schedule is AsyncConfig(stale_policy='correct')"
                )
            if getattr(self.generator, "structured_outputs", None):
                raise ValueError("algorithm.tis conflicts with generator.structured_outputs during training")

        if isinstance(self.schedule, SyncConfig) and self.schedule.mode is ScheduleMode.PIPELINED:
            raise ValueError(
                "schedule.mode='pipelined' is not a synchronous transaction "
                "plan: the on-policy pipeline is selected by schedule config "
                "type, so use PipelinedConfig instead of "
                "SyncConfig(mode='pipelined')"
            )
        if isinstance(self.schedule, PipelinedConfig):
            # The age/overlap pairing itself (age 0 <-> dcp_save, age 1 <->
            # train) is pinned by PipelinedConfig's own model validator, so
            # an inconsistent schedule never reaches this point.
            if (
                self.schedule.max_policy_age == 1
                and self.algorithm.off_policy_correction != "ppo_clip"
            ):
                raise ValueError(
                    "schedule.max_policy_age=1 trains one-version-old batches "
                    "and requires algorithm.off_policy_correction='ppo_clip' "
                    "so the off-policy correction is an explicit recipe "
                    "declaration of the existing PPO ratio/clip; got "
                    f"{self.algorithm.off_policy_correction!r}"
                )
            if self.resources.colocate_generators and self.schedule.max_policy_age == 1:
                raise ValueError(
                    "resources.colocate_generators=True requires max_policy_age=0 "
                    "and overlap='dcp_save': training requires sleeping generators"
                )
            if self.schedule.max_policy_age == 1 and self.evaluation is not None:
                raise ValueError(
                    "evaluation is unsupported for age-1 pipelined schedules: "
                    "lookahead cannot pause for frozen-policy evaluation"
                )
        if isinstance(self.algorithm, PPOConfig) and self.algorithm.critic is not None:
            # Actor-critic PPO is synchronous-only at introduction: the
            # pipelined schedule, PP/CP/TP parallelism and MTP models are loud
            # configuration errors here, never silently degraded runs. R3
            # expert replay composes with the critic arm since Task 5 — the
            # combined engine's value pre-pass activates the same replay
            # state over the identical packed routes as the training forward,
            # with the value/train observations reported separately.
            if isinstance(self.schedule, PipelinedConfig):
                raise ValueError(
                    "actor-critic PPO (algorithm.critic) does not support the "
                    "pipelined schedule: the value pre-pass and GAE targets are "
                    "only wired for the synchronous transaction"
                )
            if self.model.pp > 1:
                raise ValueError(
                    "actor-critic PPO (algorithm.critic) requires model.pp=1: "
                    "the shared-backbone value head reads decoder hidden states "
                    "on the non-pipeline path only; got "
                    f"pp={self.model.pp}"
                )
            if self.model.cp > 1:
                raise ValueError(
                    "actor-critic PPO (algorithm.critic) requires model.cp=1: "
                    "value targets align one value per packed sequence position "
                    "and context parallelism shards that alignment; got "
                    f"cp={self.model.cp}"
                )
            if self.model.tp > 1:
                raise ValueError(
                    "actor-critic PPO (algorithm.critic) requires model.tp=1: "
                    "under TP the gathered decoder hidden states would "
                    "replicate the value head on every TP rank and the "
                    "hidden-gather backward would sum the redundant value "
                    "gradients into a TP-fold amplification; got "
                    f"tp={self.model.tp}"
                )
            if getattr(self.model, "mtp_layers", None):
                # MTP layers are a resolved-model-spec property; today's
                # ModelConfig carries no such field, so this getattr is
                # defense in depth for configs that carry one anyway — the
                # engine seam re-checks the resolved spec.
                raise ValueError(
                    "actor-critic PPO (algorithm.critic) does not support MTP "
                    "models: value targets align exactly one value per main-"
                    "decoder position"
                )
        if self.physical_schedule is ScheduleMode.COLOCATED_SLEEP:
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
        if self.weights.backend == "sparse_nccl" and (self.model.pp != 1 or self.model.cp != 1):
            raise ValueError("sparse_nccl requires model.pp=1 and model.cp=1")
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
        if self.evaluation is not None and self.evaluation.seed is not None and self.generator.seed is None:
            raise ValueError("evaluation.seed requires generator.seed for paired sampling")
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
        if isinstance(self.algorithm, (DrGRPOConfig, GSPOConfig)):
            if not isinstance(self.schedule, SyncConfig):
                raise ValueError(f"{self.algorithm.name} requires a synchronous schedule")
            if isinstance(self.algorithm, GSPOConfig):
                if self.model.pp != 1 or self.model.tp != 1 or self.model.cp != 1:
                    raise ValueError("GSPO requires pp=tp=cp=1 for complete packed responses")
                if getattr(self.model, "num_mtp_layers", 0) or getattr(self.model, "mtp_layers", None):
                    raise ValueError("GSPO does not support MTP")
        elif self.algorithm.loss_reduction != "token_mean":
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
        # Masking truncates behavior support and renormalizes probabilities.
        # TIS, PPO clipping and R3 cannot restore absolute continuity; the trainer
        # must replay the grammar mask and its logsumexp normalization.
        if self.generator.structured_outputs is not None:
            raise ValueError(
                "generator.structured_outputs is evaluation/client-only until trainer grammar-mask "
                "replay and support receipts are implemented; it cannot be used for RL training"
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
        environment_factory = getattr(self.environment, "factory", None)
        if self.environment.dataset == RL_GYM_DATASET_PATH or environment_factory == RL_GYM_FACTORY_PATH:
            if self.environment.dataset_mode != "fixed_batch":
                raise ValueError("environment.dataset_mode must be fixed_batch for the pinned RL gym")
            # The RLGym pinned paths carry derived invariants no matter which
            # union arm the payload resolved to (RLGymEnvironmentConfig, plain
            # MessageEnvironmentConfig or ActorEnvironmentConfig): the
            # dataset_kwargs must be exactly the canonical RLGymConfig
            # serialization and gym.size must equal num_prompts_per_step. A
            # hand-written payload can never bypass them through union
            # fallback. Legacy titaninfra.rl.rl_gym paths already normalized
            # to the canonical home in the field validators above.
            try:
                rl_gym = RLGymConfig.model_validate(self.environment.dataset_kwargs)
            except ValidationError as exc:
                raise ValueError(
                    "environment with RLGym dataset/factory paths must carry the "
                    "serialized RLGymConfig as environment.dataset_kwargs; got "
                    f"{self.environment.dataset_kwargs!r}"
                ) from exc
            if self.environment.dataset_kwargs != rl_gym.model_dump(mode="json"):
                raise ValueError(
                    "environment.dataset_kwargs for the RL gym must be exactly the "
                    "canonical RLGymConfig serialization (the sole derived task "
                    f"configuration); got {self.environment.dataset_kwargs!r}"
                )
            if rl_gym.size != self.algorithm.num_prompts_per_step:
                raise ValueError(
                    "environment.gym.size must equal algorithm.num_prompts_per_step "
                    "for the pinned fixed_batch RL gym; use stream scheduling separately "
                    f"({rl_gym.size} != {self.algorithm.num_prompts_per_step})"
                )
        if self.environment.dataset == IF_DATASET_PATH or environment_factory == IF_FACTORY_PATH:
            # The IF pinned paths carry derived invariants no matter which
            # union arm the payload resolved to (IFEnvironmentConfig, plain
            # MessageEnvironmentConfig or ActorEnvironmentConfig): the
            # dataset_kwargs must be exactly the canonical IFGymConfig
            # serialization, max_turns must match the gym source and
            # gym.size must equal num_prompts_per_step. A hand-written
            # payload can never bypass them through union fallback.
            try:
                if_gym = IFGymConfig.model_validate(self.environment.dataset_kwargs)
            except ValidationError as exc:
                raise ValueError(
                    "environment with IF dataset/factory paths must carry the "
                    "serialized IFGymConfig as environment.dataset_kwargs; got "
                    f"{self.environment.dataset_kwargs!r}"
                ) from exc
            if self.environment.dataset_kwargs != if_gym.model_dump(mode="json"):
                raise ValueError(
                    "environment.dataset_kwargs for the IF gym must be exactly the "
                    "canonical IFGymConfig serialization (the sole derived task "
                    f"configuration); got {self.environment.dataset_kwargs!r}"
                )
            if self.environment.max_turns != if_gym.max_turns:
                raise ValueError(
                    "environment.max_turns must match the IF gym source "
                    f"({if_gym.source!r} requires {if_gym.max_turns} turns); got "
                    f"{self.environment.max_turns}"
                )
            if if_gym.size != self.algorithm.num_prompts_per_step:
                raise ValueError(
                    "environment.gym.size must equal algorithm.num_prompts_per_step "
                    "for the pinned fixed_batch IF gym; use stream scheduling separately "
                    f"({if_gym.size} != {self.algorithm.num_prompts_per_step})"
                )
        if isinstance(self.environment, MessageEnvironmentConfig):
            if self.environment.partial_rollout.mixed_version_policy == "latest_only":
                if self.algorithm.off_policy_correction is None and self.algorithm.tis is None:
                    raise ValueError("latest_only requires algorithm.off_policy_correction or algorithm.tis")
                if self.algorithm.expert_replay.enabled:
                    raise ValueError("latest_only cannot stitch mixed-version R3 captures")
                if isinstance(self.algorithm, PPOConfig) and self.algorithm.advantage_estimator == "gae":
                    raise ValueError("latest_only does not support token-level GAE")
            # R3 stitches per-turn captures into one continuous routing
            # array over the EXTEND-bridged stream on every schedule.
            if self.environment.compaction is not None:
                if self.algorithm.expert_replay.enabled:
                    raise ValueError("R3 with compaction requires verified independent segment route replay")
                if not isinstance(self.algorithm, GRPOConfig) or not isinstance(self.schedule, SyncConfig):
                    raise ValueError("compaction requires synchronous GRPO")
                if (
                    self.algorithm.tis
                    or getattr(self.model, "num_mtp_layers", 0)
                    or getattr(self.model, "mtp_layers", None)
                ):
                    raise ValueError("compaction does not support TIS or MTP")
            response_budget = self.rollout.max_response_tokens
            context_floor = self.rollout.max_prompt_tokens + response_budget
            if self.environment.max_context_tokens < context_floor:
                raise ValueError(
                    "environment.max_context_tokens must cover "
                    "rollout.max_prompt_tokens + rollout.max_response_tokens "
                    f"({self.environment.max_context_tokens} < {context_floor})"
                )
            total_context = self.environment.max_context_tokens + response_budget
            if total_context > self.train.seq_len:
                raise ValueError(
                    "environment.max_context_tokens + rollout.max_response_tokens must "
                    f"fit train.seq_len ({total_context} > {self.train.seq_len})"
                )
            server_context = self.generator.max_model_len or DEFAULT_SERVER_MAX_MODEL_LEN
            if total_context > server_context:
                raise ValueError(
                    "environment.max_context_tokens + rollout.max_response_tokens must "
                    "fit generator.max_model_len (or the runtime default "
                    f"{DEFAULT_SERVER_MAX_MODEL_LEN}) ({total_context} > {server_context})"
                )
        else:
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
