"""Typed RL configuration models.

All new RL configs use Pydantic v2 with ``extra="forbid"`` and ``frozen=True``
so misspelled or mutated fields fail loudly at construction time.
"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from titaninfra.config.diagnostics import TRAIN_OPTIONS, BlockMetricsConfig, DiagnosticsConfig, RolloutParityConfig
from titaninfra.config.message_mask import MessageMaskConfig
from titaninfra.config.model import ModelConfig
from titaninfra.config.train import TrainConfig
from titaninfra.data.inkling2_effort import INKLING_EFFORTS, InklingEffortName
from titaninfra.data.multimodal.image_budget import ImageBudgetConfig
from titaninfra.rl.agent.config import CompactionConfig as BaseCompactionConfig
from titaninfra.rl.agent.config import PartialRolloutConfig
from titaninfra.rl.agent.policy_compactor import CompactionConfig
from titaninfra.rl.backends.vllm.config import (
    DEFAULT_ROLLOUT_TEMPERATURE,
    DEFAULT_SERVER_MAX_MODEL_LEN,
    MAX_ROLLOUT_TEMPERATURE,
    MIN_ROLLOUT_TEMPERATURE,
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
from titaninfra.rl.repetition import RepetitionDetectionConfig
from titaninfra.rl.task_pair import ToolTaskPair, uses_task_pair_binding, validate_task_pair

__all__ = [
    "ActorEnvironmentConfig",
    "CISPOConfig",
    "CompositeRubricConfig",
    "CriticConfig",
    "DAPOConfig",
    "DPPOConfig",
    "DrGRPOConfig",
    "GSPOConfig",
    "IcePopConfig",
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
    "PromptFilterConfig",
    "PromptFilterResourcesConfig",
    "MessageEnvironmentConfig",
    "Inkling2MTPConfig",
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


# All token-chunked objectives must share the same division of the training
# sequence. The root validator checks it against the actual recipe width.
_LOSS_CHUNK_HELP = (
    "Positive integer chunks for the LM head and loss, default 1 (full logits). "
    "Must divide train.seq_len exactly. More chunks reduce peak logits memory at the cost of extra launches. "
    "They do not change the number of optimizer updates or the action denominator."
)


class LengthPenaltyConfig(BaseModel):
    """Prefer concise correct completions for a binary GRPO rubric."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    free_tokens: int = Field(
        default=256, ge=0,
        description="Nonnegative generated token allowance. Never charge the shortest correct sibling.",
    )
    min_delta_tokens: int = Field(
        default=64, ge=1,
        description="Ignore gaps smaller than this positive token count. Must be at most ramp_tokens.",
    )
    ramp_tokens: int = Field(
        default=2048, ge=1,
        description="Positive gap above max(free_tokens, shortest correct length) where the penalty saturates.",
    )
    max_penalty: float = Field(
        default=0.2, gt=0, lt=1,
        description="Maximum deduction in (0, 1). A correct response always scores higher than a wrong response.",
    )

    @model_validator(mode="after")
    def _check_gap(self) -> LengthPenaltyConfig:
        if self.min_delta_tokens > self.ramp_tokens:
            raise ValueError("min_delta_tokens must not exceed ramp_tokens")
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
    length_penalty: LengthPenaltyConfig | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description=(
            "Optional training-only deduction on correct binary rewards. Raw filter and evaluation scores "
            "stay unchanged. All-correct groups use mean centering without standard deviation scaling."
        ),
    )
    group_size: int = Field(
        strict=True, ge=2,
        description="Required siblings per prompt, at least 2 for a GRPO group. Fixed before truncation filtering.",
    )
    num_prompts_per_step: int = Field(
        strict=True, ge=1,
        description=(
            "Required prompt groups per draw, at least 1. Multiplied by group_size this must equal "
            "train.global_batch_size. More groups supply a deeper queue and can increase accumulation."
        ),
    )
    clip_epsilon: float = Field(gt=0)
    kl_coef: float = Field(ge=0)
    normalize_advantage: bool
    advantage_epsilon: float = Field(gt=0)
    loss_reduction: Literal["token_mean", "sequence_mean"] = "sequence_mean"
    num_loss_chunks: int = Field(default=1, strict=True, ge=1, description=_LOSS_CHUNK_HELP)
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
    num_loss_chunks: int = Field(default=1, ge=1, description=_LOSS_CHUNK_HELP)


class GSPOConfig(_OnPolicyGroupConfig):
    """Clip one geometric-mean ratio per complete packed response."""

    name: Literal["gspo"] = "gspo"
    clip_epsilon: float = Field(default=3e-4, gt=0, lt=1)
    normalize_advantage: Literal[True] = True
    advantage_epsilon: float = Field(default=1e-6, gt=0)
    loss_reduction: Literal["sequence_mean", "token_mean"] = "sequence_mean"
    num_loss_chunks: int = Field(
        default=1, description="Only 1 is valid for GSPO. Sequence clipping requires a complete response."
    )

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
    num_loss_chunks: int = Field(default=1, ge=1, description=_LOSS_CHUNK_HELP)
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


class CISPOConfig(_OnPolicyGroupConfig):
    """Truncated-importance-weight REINFORCE (CISPO, arXiv:2506.13585) with group advantages.

    The trainer builds TitanInfra's ``CISPOLoss`` with TorchTitan's token scorer.
    ``max_ratio`` caps the detached trainer/generator ratio ``p/q`` without
    zeroing the gradient. Unlike TIS (``tis: None`` pinned here), the ratio
    denominator is the generator behavior policy ``q``, not a separate
    frozen-old policy forward. Synchronous schedules only; R3 replay and
    ``off_policy_correction`` are not admitted for this objective yet.
    """

    name: Literal["cispo"] = "cispo"
    max_ratio: float = Field(default=2.0, ge=1)
    normalize_advantage: bool = True
    advantage_epsilon: float = Field(default=1e-6, gt=0)
    loss_reduction: Literal["token_mean"] = "token_mean"
    num_loss_chunks: int = Field(default=1, ge=1, description=_LOSS_CHUNK_HELP)


class IcePopConfig(_OnPolicyGroupConfig):
    """Masked-importance-weight REINFORCE (IcePop, arXiv:2510.18855) with group advantages.

    Tokens whose trainer/generator ratio ``p/q`` falls outside
    ``[ratio_mask_low, ratio_mask_high]`` receive zero gradient, while tokens
    inside the band keep their unclipped ratio weight. This band is on
    ``p/q`` (trainer over generator); it is distinct from TISConfig's
    decoupled ``old/q`` mask, so ``tis`` is pinned to ``None``. Synchronous
    schedules only.
    """

    name: Literal["icepop"] = "icepop"
    ratio_mask_low: float = Field(default=0.5, gt=0, le=1)
    ratio_mask_high: float = Field(default=5.0, ge=1)
    normalize_advantage: bool = True
    advantage_epsilon: float = Field(default=1e-6, gt=0)
    loss_reduction: Literal["token_mean"] = "token_mean"
    num_loss_chunks: int = Field(default=1, ge=1, description=_LOSS_CHUNK_HELP)

    @model_validator(mode="after")
    def _validate_band(self) -> IcePopConfig:
        if not 0 < self.ratio_mask_low <= 1 <= self.ratio_mask_high:
            raise ValueError(
                "icepop requires 0 < ratio_mask_low <= 1 <= ratio_mask_high, got "
                f"[{self.ratio_mask_low}, {self.ratio_mask_high}]"
            )
        return self


class DPPOConfig(_OnPolicyGroupConfig):
    """Divergence-trust-region policy gradient (DPPO, arXiv:2602.04879) with group advantages.

    Drops tokens whose probability ``p`` moved further than
    ``divergence_threshold`` from the generator's ``q`` in the direction
    their advantage pushes them, and truncates the detached ratio ``p/q``
    at ``max_ratio`` (kept tokens below the cap still receive gradient).
    Synchronous schedules only; TIS, R3 replay and PPO-clip correction are
    not admitted for this objective yet.
    """

    name: Literal["dppo"] = "dppo"
    divergence_threshold: float = Field(default=0.2, gt=0)
    max_ratio: float = Field(default=5.0, ge=1)
    normalize_advantage: bool = True
    advantage_epsilon: float = Field(default=1e-6, gt=0)
    loss_reduction: Literal["token_mean"] = "token_mean"
    num_loss_chunks: int = Field(default=1, ge=1, description=_LOSS_CHUNK_HELP)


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
    num_loss_chunks: int = Field(default=1, strict=True, ge=1, description=_LOSS_CHUNK_HELP)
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

    The rollout sampling point is ``temperature=0.5``, ``top_p=1``,
    ``top_k=0`` with ``processed_logprobs``.

    ``temperature`` is not pinned to 1: vLLM's ``processed_logprobs`` are
    computed from the **temperature-scaled** logits (``apply_temperature``
    runs before the top-k/top-p mask, and the processed logits are what the
    logprobs are taken from), so the trainer has to divide by the **same**
    temperature to stay bitwise equal to the server. The requirement is
    therefore that the rollout and the trainer agree, not that either is 1.
    The root :class:`RLConfig` keeps them equal.

    A reasoning model spends its budget before the answer appears and
    easily re-derives the same result in a loop at a higher temperature,
    which leaves its thinking block unclosed and the rollout unusable, so
    the default sits below 1.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    repetition_detection: RepetitionDetectionConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    message_mask: MessageMaskConfig | None = None
    effort: Annotated[float, Field(strict=True, ge=0, le=0.99, allow_inf_nan=False)] | InklingEffortName | None = Field(
        default=None,
        validation_alias=AliasChoices("effort", "reasoning_effort"),
        exclude_if=lambda value: value is None,
        description=(
            "Optional model-specific prompt control. Inkling-2 accepts finite numbers in [0, 0.99] or "
            "none, minimal, low, medium, high, xhigh, max. Fresh Mini RLTrainer runs default to none (0.0) "
            "when both effort controls are omitted. Zero does not guarantee no thinking. "
            "Omit for Kimi-VL. Rendered into prompt tokens before generation."
        ),
    )
    temperature: float = Field(
        default=DEFAULT_ROLLOUT_TEMPERATURE, strict=True,
        ge=MIN_ROLLOUT_TEMPERATURE, le=MAX_ROLLOUT_TEMPERATURE, allow_inf_nan=False,
        description=(
            "Finite temperature in [0.01, 2] (default 0.5). Shared by sampling and policy scoring. "
            "vLLM 0.35 raises smaller positive values to 0.01. Zero selects greedy decoding."
        ),
    )
    top_p: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    top_k: int = Field(default=0, strict=True, ge=0)
    max_prompt_tokens: int = Field(
        strict=True, ge=1,
        description="Required positive input token budget. Reserve space for the full response in both contexts.",
    )
    max_response_tokens: int = Field(
        strict=True, ge=1,
        description=(
            "Required positive output token budget per response, including reasoning. Prompt plus response "
            "must fit train.seq_len and the effective generator.max_model_len. Message tasks also check context."
        ),
    )
    logprobs_mode: Literal["processed_logprobs"]
    seed: int = Field(strict=True, ge=0)

    @field_validator("temperature", "top_p", mode="before")
    @classmethod
    def _reject_bool_for_floats(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"value must be a number, not a boolean: {value!r}")
        return value

    def sampling_params(self) -> dict[str, Any]:
        """The sampling point, as the generator and the trainer both see it.

        One source for the values that have to agree across the server and
        the trainer: the temperature the server divides its logits by, the
        nucleus the server masks with, the response budget the server stops
        at and the seed the server samples from. The trainer divides the
        logits by the same temperature so its logprobs stay bitwise equal
        to the server's, so a divergence here is a silent correctness bug.
        """
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_tokens": self.max_response_tokens,
            "seed": self.seed,
        }

    def apply_to_generator(self, generator: VLLMConfig) -> VLLMConfig:
        """Return the generator with this rollout's sampling point applied.

        The generator's own sampling fields become a copy of the rollout's,
        so the server samples exactly the distribution the trainer scores.
        """
        if generator.repetition_detection is not None and generator.repetition_detection != self.repetition_detection:
            raise ValueError("generator.repetition_detection must match rollout.repetition_detection")
        params = self.sampling_params()
        if self.repetition_detection is not None:
            params["repetition_detection"] = self.repetition_detection
        return generator.model_copy(update=params)


DEFAULT_COLOCATED_GPU_MEMORY_UTILIZATION = 0.40


class MonarchConfig(BaseModel):
    """Monarch resource topology for the synchronous P2 run.

    PD/EPD separation is an explicit non-goal of this phase; any field
    alluding to it is unknown and rejected by ``extra="forbid"``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    trainer_gpus: int = Field(strict=True, ge=1)
    generator_gpus: int = Field(strict=True, ge=1)
    rollout_workers: int = Field(
        strict=True, ge=1,
        description="Required number of rollout workers, at least 1. Use exactly 1 with global_rollout_pool.",
    )
    max_concurrent_rollouts: int = Field(
        strict=True, ge=1,
        description=(
            "Required positive request budget. The global pool caps in-flight requests across all TP1 engines. "
            "Each replica can accept up to ceil(budget / generator_gpus). With independent concurrent groups, "
            "provision at least group_size times max_concurrent_rollout_groups requests."
        ),
    )
    global_rollout_pool: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value,
        description=(
            "Default false. True shares request credits across all serving replicas with sticky sessions and "
            "one rollout worker. Ready groups may outnumber active requests. DP splitting happens after admission."
        ),
    )
    """Share one request budget across all generator replicas.

    A single concurrent rollout worker owns session leases and admissions.
    The controller can keep more groups ready than there are generation slots.
    Only the training batcher partitions admitted samples among training ranks.
    """
    colocate_generators: bool = Field(
        default=False, strict=True,
        description="Default false. Share trainer cards with generators. Colocated sync requires level-1 sleep.",
    )
    """Reuse trainer cards for single-GPU vLLM replicas with native sleep/wake."""
    trainer_cache_release_free_fraction: float | None = Field(
        default=None,
        strict=True,
        gt=0.0,
        lt=1.0,
        allow_inf_nan=False,
        exclude_if=lambda value: value is None,
        description=(
            "Optional free-device-memory fraction strictly between 0 and 1. Before each optimizer-warm "
            "update (policy version > 0), each trainer below this fraction releases unused CUDA allocator "
            "blocks once before image preprocessing. For example 0.06 means 6% free. This can reduce retries "
            "but synchronizes the affected rank and cannot free live tensors. None skips the check."
        ),
    )
    trainer_tail_cache_release_free_fraction: float | None = Field(
        default=None,
        strict=True,
        gt=0.0,
        lt=1.0,
        allow_inf_nan=False,
        exclude_if=lambda value: value is None,
        description=(
            "Optional free-device-memory fraction strictly between 0 and 1. On synchronous GRPO updates "
            "with policy version greater than zero and at least two microbatches, each trainer checks its "
            "device free memory once before the final microbatch model forward. A rank below this fraction "
            "releases unused CUDA allocator blocks, which can synchronize it. None skips the check."
        ),
    )
    trainer_post_step_cache_release_free_fraction: float | None = Field(
        default=None,
        strict=True,
        gt=0.0,
        lt=1.0,
        allow_inf_nan=False,
        exclude_if=lambda value: value is None,
        description=(
            "Optional free-device-memory fraction strictly between 0 and 1 for disjoint trainers. "
            "After a warm optimizer update (input policy version > 0), each rank below this threshold "
            "returns unused CUDA allocator blocks before publishing weights. For example 0.04 means "
            "4% free. This can synchronize the rank. None skips the check. Colocated runs already "
            "release training memory before waking generators."
        ),
    )
    release_trainer_cache_before_generator_start: StrictBool = Field(
        default=False,
        exclude_if=lambda value: not value,
        description=(
            "Release unused trainer CUDA cache on every rank after initialization and policy-version validation "
            "and before starting any vLLM replica. Requires colocate_generators=True."
        ),
    )
    colocated_gpu_memory_utilization: float = Field(
        default=DEFAULT_COLOCATED_GPU_MEMORY_UTILIZATION, gt=0, lt=1, allow_inf_nan=False,
        description=(
            "Finite fraction of each shared GPU targeted by vLLM, strictly between 0 and 1 (default 0.40). "
            "Leave room for resident trainer state, collectives and wake-up. Exclusive GPUs use "
            "generator.gpu_memory_utilization. This fraction cannot bound the trainer peak."
        ),
    )
    """vLLM memory target only on cards shared with the resident trainer."""
    max_concurrent_rollout_groups: int = Field(
        default=1, strict=True, ge=1,
        description=(
            "Positive concurrent prompt groups, default 1. Bounds rendering and scoring work. "
            "At most num_prompts_per_step, or the larger of that and evaluation.sample_count with a global pool."
        ),
    )
    """How many rollout groups of one step may run at once.

    The default ``1`` keeps the legacy strictly serial per-group rollout.
    With independent workers all siblings of every concurrent group must
    fit the generation budget. With a shared pool the group limit bounds
    preparation and scoring concurrency, while individual requests wait
    for a free generation slot. A fixed evaluation may use the full snapshot.
    """
    checkpoint_hash_workers: int = Field(
        default=4, strict=True, ge=1, le=16, exclude_if=lambda value: value == 4,
        description=(
            "Concurrent SHA-256 shard readers for committed task-pair or draft checkpoints. "
            "Integer 1–16, default 4, capped by the number of shards. More readers increase CPU and I/O "
            "pressure. This does not change DCP writers, file coverage or the commit barrier."
        ),
    )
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

    @property
    def allocated_gpu_count(self) -> int:
        """Number of unique GPUs authorized by the trainer/generator topology."""
        if self.colocate_generators:
            return max(self.trainer_gpus, self.generator_gpus)
        return self.trainer_gpus + self.generator_gpus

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


    @model_validator(mode="after")
    def _validate_cache_release_placement(self):
        if self.release_trainer_cache_before_generator_start and not self.colocate_generators:
            raise ValueError("release_trainer_cache_before_generator_start requires colocate_generators=True")
        if self.trainer_post_step_cache_release_free_fraction is not None and self.colocate_generators:
            raise ValueError(
                "trainer_post_step_cache_release_free_fraction requires colocate_generators=False"
            )
        return self


class RendererConfig(BaseModel):
    """Pure-Python family template selection for SFT/RL rendering."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    family: Literal["kimi_vl", "inkling2_loop"] = "kimi_vl"
    reasoning_effort: float | None = Field(
        default=None, strict=True, ge=0, le=0.99, allow_inf_nan=False, exclude_if=lambda value: value is None,
        description="Legacy numeric Inkling control. Prefer rollout.effort. If both are set they must agree.",
    )
    system_instruction: str | None = Field(default=None, exclude_if=lambda value: value is None)
    image_budget: ImageBudgetConfig | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Opt-in visual token and image dimension limits for a controlled renderer probe. "
            "Public RL training does not currently admit this option."
        ),
    )

    @model_validator(mode="after")
    def _validate_image_budget(self) -> RendererConfig:
        if self.image_budget is not None:
            if self.family != "inkling2_loop":
                raise ValueError("renderer.image_budget requires the verified Inkling image budget adapter")
            from titaninfra.data.multimodal.inkling2_image_budget import Inkling2ImageBudgetConfig

            Inkling2ImageBudgetConfig.model_validate(self.image_budget.model_dump())
        return self

    def image_prompt_limit(
        self, *, max_prompt_tokens: int | None, max_response_tokens: int | None, max_context_tokens: int | None
    ) -> int | None:
        """Resolve the full rendered prompt limit after reserving the response."""
        if self.image_budget is None:
            return None
        limits = (max_prompt_tokens, max_response_tokens, max_context_tokens)
        if any(type(value) is not int or value < 1 for value in limits):
            raise ValueError("image budgeting requires positive prompt, response and context token limits")
        prompt_limit = min(max_prompt_tokens, max_context_tokens - max_response_tokens)
        if prompt_limit < 1:
            raise ValueError("no prompt space remains after reserving the response")
        return prompt_limit


def _reject_unverified_rl_image_budget(renderer: RendererConfig) -> None:
    if getattr(renderer, "image_budget", None) is not None:
        raise ValueError(
            "renderer.image_budget is only supported in controlled renderer probes; Mini image GRPO is gated"
        )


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


class PromptFilterResourcesConfig(BaseModel):
    """Independent rollout-only resources used to screen prompt candidates.

    Screening uses one TP1 vLLM replica per GPU in the already authorized RL
    GPU union and a shared request pool with one rollout worker. It never
    starts the trainer, critic, optimizer, or online MTP training. A configured
    factory DSpark may serve its original static head for screening.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    gpu_memory_utilization: float = Field(
        default=0.85,
        gt=0.0,
        lt=1.0,
        description="vLLM memory target on each screening GPU, strictly between 0 and 1 (default 0.85).",
    )
    max_num_seqs: int = Field(
        default=16,
        ge=1,
        description="Positive per-replica sequence limit for screening vLLM servers (default 16).",
    )
    max_num_batched_tokens: int = Field(
        default=4096,
        ge=1,
        description="Positive per-replica batched-token budget, at least max_num_seqs (default 4096).",
    )
    max_concurrent_rollouts: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Positive shared screening request-credit budget. None uses authorized screening GPU count times "
            "max_num_seqs."
        ),
    )
    max_concurrent_rollout_groups: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Positive screening prompt-group concurrency. None uses the resolved screening batch width."
        ),
    )

    @model_validator(mode="after")
    def _validate_screening_budgets(self) -> PromptFilterResourcesConfig:
        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError("prompt_filter.resources.max_num_batched_tokens must be >= max_num_seqs")
        return self

    def resolve_max_concurrent_rollouts(self, authorized_gpu_count: int) -> int:
        """Resolve the shared credit count against the already authorized GPU union."""
        if type(authorized_gpu_count) is not int or authorized_gpu_count < 1:
            raise ValueError("authorized_gpu_count must be a positive integer")
        resolved = self.max_concurrent_rollouts or authorized_gpu_count * self.max_num_seqs
        if resolved > authorized_gpu_count * self.max_num_seqs:
            raise ValueError(
                "prompt_filter.resources.max_concurrent_rollouts exceeds authorized screening GPU count "
                "times max_num_seqs"
            )
        return resolved

    def resolve_max_concurrent_rollout_groups(self, filter_batch_width: int) -> int:
        """Resolve screening group concurrency against its own batch width."""
        if type(filter_batch_width) is not int or filter_batch_width < 1:
            raise ValueError("filter_batch_width must be a positive integer")
        resolved = self.max_concurrent_rollout_groups or filter_batch_width
        if resolved > filter_batch_width:
            raise ValueError("prompt_filter rollout groups exceed screening batch width")
        return resolved


class PromptFilterConfig(BaseModel):
    """Bounded pass-rate selection from the training stream before admission.

    Filtering is opt-in. The seed is independent of evaluation and advances
    once per sampling round, making selection replayable without touching
    the dataset during configuration validation.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    enabled: bool = Field(
        default=False,
        description="Enable deterministic binary-reward prompt selection from the training stream.",
    )
    sample_count: int | None = Field(
        default=None, ge=1,
        description=(
            "Number of candidate prompts read from the start of the training stream. Required when enabled; "
            "must cover every training prompt slot."
        ),
    )
    resources: PromptFilterResourcesConfig = Field(
        default_factory=PromptFilterResourcesConfig,
        description="Independent rollout-only vLLM pool settings for prompt screening.",
    )
    prompts_per_batch: int | None = Field(
        default=None, ge=1,
        description=(
            "Candidate prompts evaluated together under the frozen policy. None uses a bounded window based "
            "on screening request credits, native group size and candidate count. The last batch may be shorter. "
            "Shared group and request limits still bound concurrency."
        ),
    )
    streaming: bool = Field(
        default=False,
        exclude_if=lambda value: value is False,
        description=(
            "Share screening request and group credits across sampling rounds of each bounded "
            "candidate batch under one frozen policy, without waiting for each round to drain."
        ),
    )
    streaming_window_batches: int = Field(
        default=1,
        ge=1,
        exclude_if=lambda value: value == 1,
        description=(
            "Maximum number of consecutive logical candidate batches dispatched together at frozen v0. "
            "A positive integer, default 1. Values above 1 require streaming=true. A shorter final "
            "window is allowed. Group IDs and round seeds retain their original batch boundaries. "
            "Larger windows hold more returned trajectories on the host. Request, group and vLLM "
            "sequence limits still apply."
        ),
    )
    samples_per_prompt: int | None = Field(
        default=None, ge=2,
        description=(
            "Responses sampled per candidate prompt for pass-rate estimation. None uses algorithm.group_size; "
            "otherwise this must be a multiple of algorithm.group_size."
        ),
    )
    min_pass_rate: float = Field(
        default=0.0, ge=0.0, lt=1.0,
        description="Lower pass-rate threshold; candidate must be strictly above this value.",
    )
    max_pass_rate: float = Field(
        default=1.0, gt=0.0, le=1.0,
        description="Upper pass-rate threshold; candidate must be strictly below this value.",
    )
    min_valid_responses: int = Field(
        default=2, ge=2,
        description="Minimum valid, non-truncated responses required to evaluate a candidate prompt.",
    )
    max_truncation_rate: float = Field(
        default=1.0, ge=0.0, le=1.0,
        description="Reject a candidate only when its measured truncation rate exceeds this bound.",
    )
    seed: int = Field(
        default=1729, ge=0, le=2_147_483_647,
        description=(
            "Non-negative 32-bit signed sampling base seed, independent of evaluation.seed. "
            "Each additional group-sized sampling round increments it once."
        ),
    )

    @model_validator(mode="after")
    def _validate_filter(self) -> PromptFilterConfig:
        if not self.enabled:
            for name, field in type(self).model_fields.items():
                default = field.default_factory() if field.default_factory is not None else field.default
                if getattr(self, name) != default:
                    raise ValueError(f"disabled prompt_filter does not accept non-default {name}")
            return self
        if self.sample_count is None:
            raise ValueError("enabled prompt_filter requires sample_count")
        if self.prompts_per_batch is not None and self.prompts_per_batch > self.sample_count:
            raise ValueError("prompt_filter.prompts_per_batch must not exceed sample_count")
        if self.streaming_window_batches > 1 and not self.streaming:
            raise ValueError("prompt_filter.streaming_window_batches above 1 requires streaming=True")
        if self.min_pass_rate >= self.max_pass_rate:
            raise ValueError("prompt_filter requires min_pass_rate < max_pass_rate")
        if self.samples_per_prompt is not None and self.min_valid_responses > self.samples_per_prompt:
            raise ValueError("min_valid_responses must not exceed samples_per_prompt")
        return self

    def resolve_prompts_per_batch(self, *, authorized_gpu_count: int, group_size: int) -> int:
        """Resolve a screening window independently of the train batch width."""
        if not self.enabled or self.sample_count is None:
            raise ValueError("screening batch width requires an enabled prompt_filter with sample_count")
        if type(group_size) is not int or group_size < 1:
            raise ValueError("screening native group size must be a positive integer")
        credits = self.resources.resolve_max_concurrent_rollouts(authorized_gpu_count)
        if self.prompts_per_batch is not None:
            width = self.prompts_per_batch
        else:
            # Keep up to four credit-sized waves ready so short requests
            # can be refilled while long siblings are still generating.
            one_wave = (credits + group_size - 1) // group_size
            width = min(self.sample_count, max(4 * one_wave, self.resources.max_concurrent_rollout_groups or 1))
        self.resources.resolve_max_concurrent_rollout_groups(width)
        return width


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
    instead of lax-coerced). Independent workers evaluate in training-width
    batches. With a global pool the whole fixed snapshot is one frozen step.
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
    """Number of fixed prompts, independent of training width with a global pool."""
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


class ScheduleMode(str, Enum):  # noqa: UP042 - Preserve the public str() representation.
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

    def validate_algorithm(
        self,
        algorithm: (
            GRPOConfig | PPOConfig | DAPOConfig | DrGRPOConfig | GSPOConfig
            | CISPOConfig | IcePopConfig | DPPOConfig
        ),
    ) -> None:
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
    full_checksum_mode: Literal["stock", "profile", "pinned"] = Field(
        default="stock",
        exclude_if=lambda value: value == "stock",
        description=(
            "Implementation of complete per-worker SHA-256 readback. Stock uses vLLM, profile times blocking "
            "readback, and pinned pipelines the host copy and hash. Profile and pinned require full verification. "
            "Joint Mini DSpark uses this same mode during warm initialization and online publication."
        ),
    )
    full_checksum_buffer_mib: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        le=64,
        exclude_if=lambda value: value is None,
        description="Size of each of two pinned host buffers per worker in MiB. Pinned mode defaults to 16 MiB each.",
    )
    full_verify_interval: int = Field(default=20, ge=1)
    sparse_cpu_offload: bool = Field(default=True, strict=True)
    """Keep sparse BF16 snapshots on pinned CPU for CUDA masters, else on the master device when disabled."""
    transfer_dtype: Literal["bfloat16"] = "bfloat16"
    match_inkling2_hf_export_dtypes: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda value: value is False,
        description=(
            "Inkling-2 Mini dense NCCL publication only. Preserve FP32 tensors selected by the model's "
            "HF export rules and transmit other weights in BF16. False retains all-BF16 publication."
        ),
    )
    nccl_base_port: int = Field(default=29500, ge=1, le=65535, strict=True)
    """Base rendezvous port; replica ``i`` uses ``nccl_base_port + i``."""


    @model_validator(mode="after")
    def _validate_full_checksum(self):
        if self.match_inkling2_hf_export_dtypes and self.backend != "nccl":
            raise ValueError("weights.match_inkling2_hf_export_dtypes requires dense NCCL")
        if self.full_checksum_mode != "stock" and self.verification_mode != "full":
            raise ValueError("weights.full_checksum_mode requires verification_mode='full'")
        if self.full_checksum_buffer_mib is not None and self.full_checksum_mode != "pinned":
            raise ValueError("weights.full_checksum_buffer_mib requires full_checksum_mode='pinned'")
        return self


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


class Inkling2MTPConfig(BaseModel):
    """Detached Mini DSpark training. Omit RLConfig.mtp to disable it.

    The factory draft has three decoder layers and seven prediction depths.
    Neither value is a tunable number of in-model TorchTitan MTP layers.
    Training the draft does not enable speculative sampling on the servers.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    raw_model_path: str = Field(
        strict=True, min_length=1, pattern=r"^/.*\S$",
        description="Absolute path to the original Mini config.json and mtp.safetensors directory on all trainers.",
    )
    warm_start_path: str | None = Field(
        default=None, strict=True, pattern=r"^/.*\S$", exclude_if=lambda value: value is None,
        description=(
            "Optional absolute directory of a verified Mini SFT draft. Only fresh RL trainers read it. "
            "Import FP32 decoder weights and start private RL AdamW at step zero. Pair with the manifest SHA-256."
        ),
    )
    warm_start_manifest_sha256: str | None = Field(
        default=None, strict=True, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda value: value is None,
        description=(
            "Trusted lowercase 64-digit SHA-256 of the offline SFT manifest. Requires warm_start_path. "
            "This identity stays bound to the draft recipe and RL checkpoints across path relocation."
        ),
    )
    mtp_scale: float = Field(
        default=0.3, strict=True, gt=0, allow_inf_nan=False,
        description=(
            "Finite positive multiplier shared equally by the seven auxiliary CE terms, as in TorchTitan. "
            "Scales only the detached decoder gradients. Omit mtp to disable training."
        ),
    )
    lr: float = Field(
        default=1e-5, strict=True, gt=0, allow_inf_nan=False,
        description="Positive, finite learning rate for the independent AdamW optimizer. No target LR coupling.",
    )
    # Keep the schema-1 recipe digest and DCP identity of the original AdamW
    # defaults. Every nondefault value is included in the resolved config.
    beta1: float = Field(
        default=0.9, strict=True, ge=0, lt=1, allow_inf_nan=False, exclude_if=lambda value: value == 0.9,
        description="Draft AdamW first moment decay in [0, 1). Defaults to 0.9.",
    )
    beta2: float = Field(
        default=0.999, strict=True, ge=0, lt=1, allow_inf_nan=False, exclude_if=lambda value: value == 0.999,
        description="Draft AdamW second moment decay in [0, 1). Defaults to 0.999.",
    )
    eps: float = Field(
        default=1e-8, strict=True, gt=0, allow_inf_nan=False, exclude_if=lambda value: value == 1e-8,
        description="Finite positive stability term in the draft AdamW denominator. Defaults to 1e-8.",
    )
    weight_decay: float = Field(
        default=0.0, strict=True, ge=0, allow_inf_nan=False, exclude_if=lambda value: value == 0.0,
        description="Finite nonnegative decoupled decay on every private draft parameter. Zero disables decay.",
    )
    max_grad_norm: float = Field(
        default=1.0, strict=True, gt=0, allow_inf_nan=False,
        description="Positive, finite global L2 clip bound on the averaged draft gradients only.",
    )
    anchors_per_microbatch: int = Field(
        default=4, strict=True, ge=1, le=64,
        description=(
            "Maximum selected anchors per rank per microbatch, 1–64. A higher cap improves potential coverage "
            "and may select different positions. It increases draft work without increasing anchor_chunk_size."
        ),
    )
    anchors_per_document: int | None = Field(
        default=None, strict=True, ge=1, le=32, exclude_if=lambda value: value is None,
        description=(
            "Optional 1–32 evenly spaced eligible anchors per packed document. None samples by microbatch. "
            "Requires an explicit max_num_documents with the product bounded by anchors_per_microbatch. "
            "The selector keeps each document's training positions stable when documents are repacked."
        ),
    )
    anchor_chunk_size: int = Field(
        default=1, strict=True, ge=1, le=32,
        description=(
            "Process 1–32 anchors per draft forward and backward, at most anchors_per_microbatch. This bounds "
            "context and vocabulary memory. Chunking does not change which anchors or depth counts are selected."
        ),
    )

    @model_validator(mode="after")
    def _check_chunk(self) -> Inkling2MTPConfig:
        if (self.warm_start_path is None) != (self.warm_start_manifest_sha256 is None):
            raise ValueError("warm_start_path and warm_start_manifest_sha256 must be provided together")
        if self.anchors_per_document is not None and self.anchors_per_document > self.anchors_per_microbatch:
            raise ValueError("anchors_per_document must be <= anchors_per_microbatch")
        if self.anchor_chunk_size > self.anchors_per_microbatch:
            raise ValueError("anchor_chunk_size must be <= anchors_per_microbatch")
        return self


def _validate_rl_vision_training(model, train):
    """Keep RL vision updates disabled until their weight publication is verified."""
    options = getattr(train, "vision_training", None)
    if options is None:
        return
    from titaninfra.config.vision_training import VisionTrainingConfig

    if not isinstance(options, VisionTrainingConfig):
        raise ValueError("train.vision_training must be a validated VisionTrainingConfig")
    groups = (options.backbone, options.connector)
    if not any(group is not None for group in groups):
        raise ValueError("train.vision_training requires an explicit backbone or connector freeze")
    if any(group is not None and group.freeze is not True for group in groups):
        raise ValueError("RL vision training requires verified weight publication; only explicit freezes are supported")
    if model.family not in ("inkling2_loop", "kimi_vl", "kimi_k2_7") or model.pp != 1:
        raise ValueError("RL vision freezing requires a declared Inkling or Kimi-VL layout with pp=1")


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
    deterministic_training: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value,
        description=(
            "Enable TorchTitan strict deterministic training and bind Mini projected FlexAttention to its "
            "deterministic compiler options. Requires an explicit train.seed, synchronous Mini GRPO, "
            "standard EP and model.compile=False. Default false. Does not control vLLM sampling or dispatch."
        ),
    )
    deterministic_flex_dynamic: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value,
        description=(
            "Opt in to dynamic-from-first-call compilation of Mini projected FlexAttention in deterministic "
            "synchronous GRPO. Keeps the masks and deterministic kernel options. Sparse-mask and stride guards "
            "can still trigger recompilation, and the first compile may take longer. Changes training replay "
            "identity and must match the source checkpoint. Default false preserves the automatic shape policy."
        ),
    )
    inkling2_pre_w2: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value,
        description=(
            "Opt in to scaling Mini's FP32 SiTU-GLU activations by the actual router scores before the single "
            "BF16 cast and W2. Changes training numerics and checkpoint identity; sends one additional "
            "differentiable FP32 scalar per route. Restricted to ordinary synchronous single-turn EP8 AdamW "
            "without R3, MTP or other unverified combinations. Default false retains the original expert math."
        ),
    )
    max_num_documents: int | None = Field(
        default=None, strict=True, gt=0, exclude_if=lambda value: value is None,
        description=(
            "Positive document cap per packed local microbatch. Default None lets the packer fill its token budget. "
            "1 isolates documents. A higher cap can reduce padding and microbatch count without changing row width."
        ),
    )
    """Maximum rollout documents packed per local microbatch. One disables co-packing."""
    packed_trim_alignment: int | None = Field(
        default=None, strict=True, ge=1, exclude_if=lambda value: value is None,
        description=(
            "Optional execution width alignment in tokens. None keeps the original packed width. "
            "A positive multiple of algorithm.num_loss_chunks dividing train.seq_len trims only "
            "the common right padding of a complete DP row. Try 128 or 256 for block-causal FlexAttention. "
            "Requires standard EP and no Muon QK-Clip. Disables fixed training graphs. "
            "Requires synchronous token-mean GRPO without TIS or MTP, TP=CP=PP=1 and local_batch_size=1."
        ),
    )
    balance_packed_rows: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value,
        description=(
            "Default false. Swap complete leaves between matching shards of two explicit HSDP replicas "
            "for GRPO without TIS and PP=CP=1. Balance loss and routing token counts and image patches. "
            "Fixed-width activations and the largest individual leaf are unchanged."
        ),
    )
    """Balance complete packed rows across two HSDP replicas before rank selection.

    The trainer preserves shard coordinates and admission order. Swaps must
    improve a measured token or vision workload without regressing the others.
    """
    renderer: RendererConfig = Field(default_factory=RendererConfig)
    algorithm: (
        GRPOConfig | PPOConfig | DAPOConfig | DrGRPOConfig | GSPOConfig
        | CISPOConfig | IcePopConfig | DPPOConfig
    )
    environment: (
        FunctionEnvConfig
        | RLGymEnvironmentConfig
        | IFEnvironmentConfig
        | MessageEnvironmentConfig
        | ActorEnvironmentConfig
    )
    rubric: FunctionRubricConfig | CompositeRubricConfig
    task_pair: ToolTaskPair | None = Field(default=None, exclude_if=lambda value: value is None)
    rollout: RolloutConfig
    prompt_filter: PromptFilterConfig | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Optional deterministic pass-rate filter for a finite prefix of the training stream.",
    )
    resources: MonarchConfig
    mtp: Inkling2MTPConfig | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Optional detached online Mini DSpark training. Independent of vLLM speculation. None disables it.",
    )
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

    @model_validator(mode="before")
    @classmethod
    def _normalize_train_backend(cls, value: Any) -> Any:
        if not isinstance(value, dict) or "train" not in value:
            return value
        train = value["train"]
        # Rollout supplies batches directly. Use the non-Grain optimizer path
        # without requiring callers to configure a file reader for RL.
        if isinstance(train, TrainConfig):
            if train.data_backend == "in_memory":
                return value
            data = dict(value)
            data["train"] = train.model_copy(update={"data_backend": "in_memory"})
            return data
        if isinstance(train, dict) and train.get("data_backend", "grain") == "grain":
            data = dict(value)
            data["train"] = {**train, "data_backend": "in_memory"}
            return data
        return value

    @model_serializer(mode="wrap")
    def _serialize_recipe(self, handler):
        values = handler(self)
        if "train" in values:
            values["train"].pop("diagnostics", None)
        if self.rollout.effort is not None and "renderer" in values:
            # The typed rollout keeps the original name or value. Reconstruct
            # the resolved template control on load without a second input.
            values["renderer"].pop("reasoning_effort", None)
        return values

    def model_copy(self, *, update=None, deep=False):
        coupled = {"diagnostics", "train", "mtp", "rollout", "renderer", "generator", "model", "algorithm"}
        flex_guard = {"deterministic_training", "model", "schedule", "algorithm", "train"}
        if not update or (
            self.mtp is None
            and not (update.keys() & coupled)
            and "deterministic_flex_dynamic" not in update
            and "inkling2_pre_w2" not in update
            and not self.inkling2_pre_w2
            and not (self.deterministic_flex_dynamic and update.keys() & flex_guard)
        ):
            return super().model_copy(update=update, deep=deep)
        values = {key: getattr(self, key) for key in self.model_fields_set}
        if "rollout" in update:
            # Pydantic copies are unvalidated by default. Rebuild the previous
            # mirrors from the new rollout, but validate explicit overrides.
            incoming_rollout = RolloutConfig.model_validate(update["rollout"])
            update = {**update, "rollout": incoming_rollout}
            if "generator" not in update:
                mirrors = set(self.rollout.sampling_params()) | {"repetition_detection"}
                values["generator"] = self.generator.model_dump(exclude=mirrors, exclude_unset=True)
            if "renderer" not in update and (self.rollout.effort is not None or incoming_rollout.effort is not None):
                values["renderer"] = self.renderer.model_dump(exclude={"reasoning_effort"})
        if "diagnostics" in update and "train" not in update:
            incoming = DiagnosticsConfig.model_validate(update["diagnostics"])
            if "resources" in incoming.model_fields_set:
                values["train"] = self.train.model_copy(update={"diagnostics": DiagnosticsConfig()})
        result = type(self).model_validate(values | update)
        return result.model_copy(deep=True) if deep else result

    def _resolve_policy_replay(self) -> None:
        """Resolve model-dependent defaults before checking any incompatible modes."""
        original = self.algorithm.expert_replay
        spec = original.resolve_policy(self.model)
        if not spec.enabled:
            return
        if isinstance(self.algorithm, _OnPolicyGroupConfig):
            raise ValueError("expert_replay (R3) is unverified for this objective")
        if original is not spec:
            object.__setattr__(self, "algorithm", self.algorithm.model_copy(update={"expert_replay": spec}))
        changes = {}
        explicit = self.generator.model_fields_set
        if "enable_prefix_caching" not in explicit:
            changes["enable_prefix_caching"] = True
        if (
            self.model.name == "inkling2_loop/Mini"
            and "enabled" not in original.model_fields_set
            and self.environment.max_turns == 1
            and "inkling2_r3_cache_isolation" not in explicit
            and self.generator.cache_salt is None
        ):
            changes["inkling2_r3_cache_isolation"] = True
        if changes:
            generator = VLLMConfig.model_validate({**self.generator.model_dump(exclude_unset=True), **changes})
            object.__setattr__(self, "generator", generator)

    @model_validator(mode="after")
    def _validate_recipe(self) -> RLConfig:
        self._resolve_policy_replay()
        if self.model.ac_offload_block_input:
            raise ValueError("ac_offload_block_input requires ordinary Grain training and is unsupported in RL")
        _validate_rl_vision_training(self.model, self.train)
        periodic = getattr(self.train.logging, "diagnostics", None)
        if periodic is not None:
            for name in ("moe_health", "sv_entropy", "weight_norm"):
                if getattr(periodic, name).enabled:
                    raise ValueError(f"unsupported RL diagnostics: {name}")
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
        if self.prompt_filter is not None and self.prompt_filter.enabled:
            prompt_filter = self.prompt_filter
            if not isinstance(self.schedule, SyncConfig):
                raise ValueError("prompt_filter requires a synchronous schedule")
            if not isinstance(self.algorithm, GRPOConfig):
                raise ValueError("prompt_filter supports standard GRPO only")
            if type(self.environment) not in (FunctionEnvConfig, MessageEnvironmentConfig):
                raise ValueError("prompt_filter supports function or message environments only")
            if self.environment.dataset_mode != "stream" or self.environment.max_turns != 1:
                raise ValueError("prompt_filter requires a single-turn stream environment")
            if not isinstance(self.rubric, FunctionRubricConfig):
                raise ValueError("prompt_filter requires a single function rubric with binary scoring")
            if self.rollout_test is not None:
                raise ValueError("prompt_filter cannot be combined with rollout_test")
            per_prompt = prompt_filter.samples_per_prompt or self.algorithm.group_size
            if per_prompt % self.algorithm.group_size:
                raise ValueError("prompt_filter.samples_per_prompt must be a multiple of algorithm.group_size")
            if prompt_filter.min_valid_responses > per_prompt:
                raise ValueError("prompt_filter.min_valid_responses must not exceed effective samples_per_prompt")
            authorized_gpus = self.resources.allocated_gpu_count
            if self.resources.device_ids is not None and len(self.resources.device_ids) < authorized_gpus:
                raise ValueError(
                    "prompt_filter requires resources.device_ids to include at least the authorized screening GPU "
                    f"count ({len(self.resources.device_ids)} < {authorized_gpus})"
                )
            prompt_filter.resolve_prompts_per_batch(
                authorized_gpu_count=authorized_gpus, group_size=self.algorithm.group_size
            )
            filter_http_port = urlsplit(self.generator.base_url).port
            if filter_http_port is None or filter_http_port + authorized_gpus - 1 > 65535:
                raise ValueError(
                    "prompt_filter requires an explicit generator.base_url port with a valid contiguous screening "
                    f"range for {authorized_gpus} replicas"
                )
            required = self.train.steps * self.algorithm.num_prompts_per_step
            if prompt_filter.sample_count < required:
                raise ValueError(f"prompt_filter.sample_count must cover all training prompt slots ({required})")
            if self.generator.seed is None:
                raise ValueError("prompt_filter requires generator.seed for auditable request_seed values")
            rounds = per_prompt // self.algorithm.group_size
            filter_first = prompt_filter.seed
            filter_last = filter_first + rounds - 1
            if filter_last > 2_147_483_647:
                raise ValueError("prompt_filter seed + sampling rounds must fit a signed 32-bit seed")
            if self.evaluation is not None and self.evaluation.seed is not None:
                evaluation_first = self.evaluation.seed
                if filter_first <= evaluation_first <= filter_last:
                    raise ValueError(
                        "evaluation.seed overlaps prompt_filter seed + sampling rounds"
                    )
        effort = self.rollout.effort
        if effort is not None or self.renderer.reasoning_effort is not None:
            if self.model.family != "inkling2_loop" or self.renderer.family != "inkling2_loop":
                raise ValueError(
                    f"rollout.effort is unsupported for model {self.model.name} and {self.renderer.family}"
                )
            if effort is not None:
                level = float(INKLING_EFFORTS[effort]) if isinstance(effort, str) else effort
                if self.renderer.reasoning_effort is not None and self.renderer.reasoning_effort != level:
                    raise ValueError("renderer.reasoning_effort must agree with rollout.effort")
                object.__setattr__(self, "renderer", self.renderer.model_copy(update={"reasoning_effort": level}))
        if self.weights.match_inkling2_hf_export_dtypes and self.model.name != "inkling2_loop/Mini":
            raise ValueError("weights.match_inkling2_hf_export_dtypes requires inkling2_loop/Mini")
        if self.model.family == "inkling2_loop" or self.renderer.family == "inkling2_loop":
            if self.model.name != "inkling2_loop/Mini" or self.renderer.family != "inkling2_loop":
                raise ValueError("inkling2_loop/Mini requires the inkling2_loop renderer")
            if (self.model.tp, self.model.cp, self.model.pp) != (1, 1, 1) or self.model.ep_backend != "standard":
                raise ValueError("inkling2_loop requires tp=cp=pp=1 and standard EP")
            if (not isinstance(self.schedule, SyncConfig) or not isinstance(self.algorithm, GRPOConfig)
                    or self.weights.backend != "nccl"):
                raise ValueError("inkling2_loop requires synchronous GRPO with NCCL")
            if self.generator.image_inputs:
                raise ValueError("inkling2_loop image_inputs requires verified vLLM content_parts and weight sync")
        _reject_unverified_rl_image_budget(self.renderer)
        if self.resources.trainer_tail_cache_release_free_fraction is not None and (
            not isinstance(self.schedule, SyncConfig)
            or not isinstance(self.algorithm, GRPOConfig)
            or self.model.pp != 1
        ):
            raise ValueError(
                "resources.trainer_tail_cache_release_free_fraction requires synchronous GRPO with model.pp=1"
            )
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
        if self.train.deterministic_training:
            raise ValueError("Use RLConfig.deterministic_training for RL. The nested train option controls Grain only.")
        if self.deterministic_training and (
            self.train.seed is None
            or self.model.name != "inkling2_loop/Mini"
            or self.model.ep_backend != "standard" or self.model.compile
            or not isinstance(self.schedule, SyncConfig) or not isinstance(self.algorithm, GRPOConfig)
        ):
            raise ValueError(
                "deterministic_training requires an explicit train.seed, synchronous Mini GRPO, "
                "standard EP and model.compile=False"
            )
        if self.deterministic_flex_dynamic and (
            not self.deterministic_training
            or self.model.attn_backend != "flex"
            or (self.model.cp, self.model.pp) != (1, 1)
        ):
            raise ValueError(
                "deterministic_flex_dynamic requires deterministic_training with Mini FlexAttention and CP=PP=1"
            )
        if self.inkling2_pre_w2 and (
            self.model.name != "inkling2_loop/Mini"
            or (self.model.dp_replicate, self.model.dp_shard, self.model.ep) != (1, 8, 8)
            or (self.model.tp, self.model.cp, self.model.pp) != (1, 1, 1)
            or self.resources.trainer_gpus != 8
            or self.model.ep_backend != "standard"
            or (self.model.dtype, self.model.param_dtype, self.model.ac_mode, self.model.attn_backend)
            != ("bf16", "fp32", "full", "flex")
            or self.model.compile or self.model.use_mxfp8 or self.model.lora_rank is not None
            or self.model.cpu_offload or self.model.ac_offload_block_input
            or self.model.moe_top_k is not None
            or self.model.moe_aux_loss_coeff is not None or self.model.moe_load_balance_coeff is not None
            or not self.model.freeze_expert_bias or self.model.freeze_router
            or self.train.optimizer_name != "AdamW" or self.train.vision_training is not None
            or not self.deterministic_training
            or self.train.use_torchtitan_npu or self.train.torchtitan_overrides or self.train.moe_bias_schedule
            or self.train.freeze_params not in (None, [], ["vision_encoder"])
            or self.train.exclude_from_loading
            or self.train.last_save_model_only or self.train.last_save_in_hf
            or self.train.initial_load_model_only is False
            or (self.train.initial_load_path is not None and not self.train.initial_load_in_hf)
            or not isinstance(self.schedule, SyncConfig) or not isinstance(self.algorithm, GRPOConfig)
            or self.algorithm.tis is not None or self.algorithm.expert_replay.enabled
            or self.algorithm.length_penalty is not None
            or type(self.environment) not in (FunctionEnvConfig, MessageEnvironmentConfig)
            or self.environment.max_turns != 1
            or self.rollout.message_mask or self.generator.image_inputs
            or self.task_pair is not None or self.mtp is not None
        ):
            raise ValueError(
                "inkling2_pre_w2 requires ordinary single-turn synchronous Mini GRPO with standard EP8 "
                "(1x8 DP, TP=CP=PP=1), BF16/FP32 full-AC Flex, AdamW, frozen expert bias, native trainable router, "
                "deterministic training and full committed checkpoint state. Replay, auxiliary and draft objectives "
                "and public image training are outside this profile."
            )
        if self.diagnostics.inkling2_mtp_loss_probe and (
            self.mtp is None or self.model.name != "inkling2_loop/Mini"
        ):
            raise ValueError("diagnostics.inkling2_mtp_loss_probe requires Mini MTP training")
        runtime_probe = self.diagnostics.inkling2_muon_runtime_probe
        expert_probe = self.diagnostics.inkling2_muon_expert_probe
        if (expert_probe or runtime_probe) and not (
            self.deterministic_training
            and self.model.name == "inkling2_loop/Mini"
            and self.mtp is not None
            and isinstance(self.algorithm, GRPOConfig)
            and self.algorithm.expert_replay.enabled
            and self.train.optimizer_name == "MuonAdamW"
            and self.train.muon_ns_dtype == "bf16"
            and not self.train.muon_gather_mode
        ):
            raise ValueError(
                "inkling2_muon_expert_probe and inkling2_muon_runtime_probe require deterministic "
                "Mini GRPO with MTP and R3, and MuonAdamW with BF16 Newton-Schulz and gather mode disabled"
            )
        if expert_probe and not self.diagnostics.inkling2_forward_probe:
            raise ValueError("inkling2_muon_expert_probe requires inkling2_forward_probe")
        if runtime_probe and not (
            self.model.ep == self.model.dp_shard == 8
            and self.model.dp_replicate == self.model.tp == self.model.pp == self.model.cp == 1
            and self.train.muon_ns_inductor_deterministic is False
        ):
            raise ValueError("inkling2_muon_runtime_probe requires DP8/EP8 and muon_ns_inductor_deterministic=False")
        if self.diagnostics.inkling2_mix_probe and not self.diagnostics.inkling2_router_probe:
            raise ValueError("diagnostics.inkling2_mix_probe requires diagnostics.inkling2_router_probe")
        if self.diagnostics.inkling2_router_probe and not self.diagnostics.inkling2_forward_probe:
            raise ValueError("diagnostics.inkling2_router_probe requires diagnostics.inkling2_forward_probe")
        if self.diagnostics.inkling2_forward_probe and not (
            self.deterministic_training and self.mtp is not None and self.algorithm.expert_replay.enabled
        ):
            raise ValueError("diagnostics.inkling2_forward_probe requires deterministic Mini MTP training with R3")
        if (self.generator.inkling2_dspark is not None or self.generator.inkling2_single_decode_split) and (
            self.model.name != "inkling2_loop/Mini"
            or self.model.tp != 1
            or not isinstance(self.algorithm, GRPOConfig)
            or not isinstance(self.schedule, SyncConfig)
            or not self.resources.colocate_generators
            or self.physical_schedule is not ScheduleMode.COLOCATED_SLEEP
            or self.weights.backend != "nccl"
            or not self.algorithm.expert_replay.enabled
        ):
            raise ValueError(
                f"generator.{'inkling2_dspark' if self.generator.inkling2_dspark else 'inkling2_single_decode_split'} "
                "requires Inkling-2-Mini TP1, synchronous GRPO, "
                "dense NCCL, expert replay (R3) and supported co-located sleep"
            )
        if self.generator.inkling2_dspark == "online" and (
            self.mtp is None or self.weights.verification_mode != "full"
        ):
            raise ValueError("generator.inkling2_dspark='online' requires mtp training and full target verification")
        warm_online = (
            self.generator.inkling2_dspark == "online"
            and self.mtp is not None
            and self.mtp.warm_start_manifest_sha256 is not None
        )
        if warm_online != (self.generator.inkling2_warm_target_pair_sha256 is not None):
            raise ValueError(
                "generator.inkling2_warm_target_pair_sha256 is required and only allowed for online DSpark "
                "with an SFT warm start"
            )
        if self.mtp is not None:
            per_document = self.mtp.anchors_per_document
            if per_document is not None and (
                self.max_num_documents is None
                or self.max_num_documents * per_document > self.mtp.anchors_per_microbatch
            ):
                raise ValueError(
                    "mtp.anchors_per_document requires max_num_documents and "
                    "max_num_documents * anchors_per_document <= anchors_per_microbatch"
                )
            if (
                self.model.name != "inkling2_loop/Mini"
                or self.model.dtype != "bf16"
                or (self.model.tp, self.model.cp, self.model.pp) != (1, 1, 1)
                or self.model.ep_backend != "standard" or self.model.compile
                or getattr(self.model, "mtp_layers", None) or getattr(self.model, "num_mtp_layers", 0)
                or self.train.local_batch_size != 1 or self.train.async_checkpoint != "disabled"
                or not isinstance(self.schedule, SyncConfig)
                or self.algorithm.name != "grpo" or self.algorithm.tis is not None
                or self.algorithm.loss_reduction != "token_mean" or self.rollout.message_mask is not None
                or self.environment.max_turns != 1 or self.packed_trim_alignment is not None
            ):
                raise ValueError(
                    "mtp requires detached BF16 Inkling-2-Mini single-turn synchronous token-mean GRPO, "
                    "standard EP, TP=CP=PP=1, local_batch_size=1, synchronous checkpoints, "
                    "no model compile, embedded MTP, TIS, message weighting or packed trimming"
                )
        if self.packed_trim_alignment is not None:
            alignment = self.packed_trim_alignment
            # QK-Clip can aggregate query maxima over padded positions. A
            # shorter input must not silently change its optimizer update.
            if self.train.optimizer_name == "MuonAdamW" and self.train.muon_qk_clip_tau is not None:
                raise ValueError("packed_trim_alignment cannot be combined with Muon QK-Clip")
            if (
                not isinstance(self.schedule, SyncConfig)
                or self.algorithm.name != "grpo" or self.algorithm.tis is not None
                or self.algorithm.loss_reduction != "token_mean"
                or (self.model.tp, self.model.cp, self.model.pp) != (1, 1, 1)
                or self.model.attn_backend != "flex" or self.model.attn_mask_type != "block_causal"
                or getattr(self.model, "num_mtp_layers", 0) or getattr(self.model, "mtp_layers", None)
                or self.train.local_batch_size != 1
                or (self.model.ep > 1 and self.model.ep_backend != "standard")
            ):
                raise ValueError(
                    "packed_trim_alignment requires synchronous token-mean GRPO without TIS or MTP, "
                    "block-causal FlexAttention, standard EP, TP=CP=PP=1 and train.local_batch_size=1"
                )
            if self.train.seq_len % alignment or alignment % self.algorithm.num_loss_chunks:
                raise ValueError(
                    "packed_trim_alignment must divide train.seq_len and be a multiple of algorithm.num_loss_chunks"
                )
        if self.diagnostics.packed_extent_shadow and (
            not isinstance(self.algorithm, GRPOConfig) or self.algorithm.tis is not None
            or (self.model.tp, self.model.cp, self.model.pp) != (1, 1, 1)
        ):
            # A TIS pass rebinds masks in the local column while another thread
            # would still be reading the full, pre-correction host grid.
            raise ValueError("diagnostics.packed_extent_shadow requires GRPO without TIS and TP=CP=PP=1")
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
            if self.generator.sleep_level != 1 and not (
                self.generator.factory_sleep_retention and self.weights.verification_mode == "full"
            ):
                raise ValueError(
                    "P2 schedule.mode='colocated_sleep' requires "
                    "generator.sleep_level=1 unless Mini factory DSpark retains visual.* and draft.* "
                    "with full target verification"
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
        if (
            self.environment.timeout_seconds is not None
            and self.generator.request_timeout_seconds is not None
        ):
            # The environment timeout wraps the whole rollout, and the HTTP
            # request timeout bounds the transport underneath it. A request
            # timeout below the environment timeout aborts the socket first,
            # so the rollout never reaches its own deadline and the group
            # ends up without a reward. A longer request timeout is fine:
            # the environment deadline still applies. ``None`` on either
            # side disables that deadline, and the token budget is the bound.
            if self.generator.request_timeout_seconds < self.environment.timeout_seconds:
                raise ValueError(
                    "generator.request_timeout_seconds must not be below "
                    "environment.timeout_seconds "
                    f"({self.generator.request_timeout_seconds} < "
                    f"{self.environment.timeout_seconds})"
                )
        server_context = self.generator.max_model_len or DEFAULT_SERVER_MAX_MODEL_LEN
        if rollout_budget > server_context:
            raise ValueError(
                "rollout.max_prompt_tokens + rollout.max_response_tokens must "
                "fit generator.max_model_len (or the runtime default "
                f"{DEFAULT_SERVER_MAX_MODEL_LEN}) ({rollout_budget} > {server_context})"
            )
        if self.balance_packed_rows and (
            self.model.dp_replicate != 2 or self.model.dp_shard < 1
            or self.resources.trainer_gpus != 2 * self.model.dp_shard
            or self.model.pp != 1 or self.model.cp != 1
            or self.algorithm.name != "grpo" or self.algorithm.tis is not None
        ):
            raise ValueError(
                "balance_packed_rows requires GRPO without TIS, two explicit HSDP replicas "
                "covering the trainer ranks, and PP=CP=1"
            )
        shared_pool = self.resources.global_rollout_pool
        replicas = self.resources.generator_gpus
        per_replica = (self.resources.max_concurrent_rollouts + replicas - 1) // replicas
        effective_num_seqs = self.generator.max_num_seqs or per_replica
        if shared_pool:
            if self.resources.rollout_workers != 1:
                raise ValueError("resources.global_rollout_pool requires exactly one concurrent rollout worker")
            if effective_num_seqs < per_replica:
                raise ValueError(
                    "generator.max_num_seqs must cover the global pool's per-replica "
                    f"capacity ({effective_num_seqs} < {per_replica})"
                )
        if self.generator.max_num_batched_tokens is not None:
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
            and not shared_pool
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
        if shared_pool:
            max_groups = max(
                self.algorithm.num_prompts_per_step,
                self.evaluation.sample_count if self.evaluation is not None else 0,
            )
            if rollout_groups > max_groups:
                raise ValueError(
                    "max_concurrent_rollout_groups must not exceed the largest "
                    f"training or evaluation prompt count ({rollout_groups} > {max_groups})"
                )
        elif rollout_groups > 1:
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
        if isinstance(self.algorithm, (DrGRPOConfig, GSPOConfig, CISPOConfig, IcePopConfig, DPPOConfig)):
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
            self.rollout.top_p == 1
            and self.rollout.top_k == 0
        ):
            raise ValueError(
                "RL requires an unmasked sampling point "
                "(rollout.top_p=1, top_k=0) so the trainer can reproduce the "
                f"server's nucleus; got "
                f"top_p={self.rollout.top_p}, top_k={self.rollout.top_k}"
            )
        if self.generator.inkling2_r3_cache_isolation and (
            self.model.name != "inkling2_loop/Mini"
            or not self.algorithm.expert_replay.enabled
            or self.environment.max_turns != 1
            or (isinstance(self.environment, MessageEnvironmentConfig) and self.environment.compaction is not None)
        ):
            raise ValueError("generator.inkling2_r3_cache_isolation requires single-turn Inkling-2-Mini R3")
        if self.algorithm.expert_replay.enabled:
            mask = self.rollout.message_mask
            if mask is not None and mask.supervise_only is not None:
                raise ValueError(
                    "rollout.message_mask.supervise_only requires per-token supervision weights, "
                    "which algorithm.expert_replay does not support"
                )
            spec = self.algorithm.expert_replay
            if self.model.name == "kimi_k2_7/Kimi-VL-A3B":
                if spec.loop_start is not None:
                    raise ValueError("kimi_k2_7 expert replay is non-loop; loop bounds must be None")
                if (spec.num_hidden_layers, spec.top_k, spec.num_experts) != (27, 6, 64):
                    raise ValueError("expert_replay topology for Kimi-VL-A3B must be (27, 6, 64)")
            elif self.model.family == "inkling2_loop":
                from titaninfra.models.inkling2_loop.flavors import (
                    MODEL_FLAVORS as INKLING2_LOOP_FLAVORS,
                )

                shape = INKLING2_LOOP_FLAVORS.get(self.model.flavor)
                if shape is None:
                    raise ValueError(
                        f"algorithm.expert_replay inkling2_loop flavor {self.model.flavor!r} is unknown"
                    )
                expected_loop = (shape.loop.start, shape.loop.end, shape.loop.passes)
                got_loop = (spec.loop_start, spec.loop_end, spec.loop_passes)
                if got_loop != expected_loop:
                    raise ValueError(
                        f"expert_replay loop bounds {got_loop} do not match model "
                        f"loop {expected_loop}; use ExpertReplayConfig.from_model_config(model_spec)"
                    )
                if (spec.num_hidden_layers, spec.top_k, spec.num_experts) != (
                    shape.num_layers,
                    shape.top_k,
                    shape.num_experts,
                ):
                    raise ValueError(
                        f"expert_replay topology ({spec.num_hidden_layers}, {spec.top_k}, {spec.num_experts}) "
                        f"does not match {self.model.name} ({shape.num_layers}, {shape.top_k}, {shape.num_experts})"
                    )
            else:
                raise ValueError(
                    "algorithm.expert_replay supports only "
                    "model.name='kimi_k2_7/Kimi-VL-A3B' or inkling2_loop flavors; got "
                    f"{self.model.name!r}"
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
        # The generator samples the distribution the trainer scores, so the
        # sampling point has one source: the rollout. A generator that left
        # a field at its default inherits it; a generator that set the field
        # to something else is a recipe mistake and is reported, because
        # silently picking one side would hide a divergence between what the
        # server samples and what the trainer scores.
        explicit = self.generator.model_fields_set
        sampling_mismatches = []
        for field, rollout_value in (
            ("temperature", self.rollout.temperature),
            ("top_p", self.rollout.top_p),
            ("top_k", self.rollout.top_k),
            ("max_tokens", self.rollout.max_response_tokens),
            ("seed", self.rollout.seed),
        ):
            generator_value = getattr(self.generator, field)
            if generator_value == rollout_value:
                continue
            if field in explicit:
                sampling_mismatches.append(
                    f"{field} (generator={generator_value}, rollout={rollout_value})"
                )
        if sampling_mismatches:
            raise ValueError(
                "generator and rollout sampling/token budgets must agree: "
                + ", ".join(sampling_mismatches)
                + "; the rollout is the source of the sampling point"
            )
        object.__setattr__(
            self, "generator", self.rollout.apply_to_generator(self.generator)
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
        validate_task_pair(self)
        if self.resources.checkpoint_hash_workers != 4 and self.mtp is None and not uses_task_pair_binding(self):
            raise ValueError("resources.checkpoint_hash_workers requires a bound task pair or independent MTP")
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
            # MessageRollout checks the rendered input before each generation.
            # Only a subsequent turn must fit the previous reply into that input.
            context_floor = self.rollout.max_prompt_tokens
            required_input = "rollout.max_prompt_tokens"
            if self.environment.max_turns > 1:
                context_floor += response_budget
                required_input += " + rollout.max_response_tokens"
            if self.environment.max_context_tokens < context_floor:
                raise ValueError(
                    f"environment.max_context_tokens must cover {required_input} "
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
