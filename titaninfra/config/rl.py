"""Typed RL configuration models.

All new RL configs use Pydantic v2 with ``extra="forbid"`` and ``frozen=True``
so misspelled or mutated fields fail loudly at construction time.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeVar
from urllib.parse import urlsplit

from pydantic import (
    AliasChoices,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from titaninfra.config._base import ConfigModel
from titaninfra.config._callable import (
    GroupRewardReference,
    RewardReference,
    RewardTermReference,
    VectorFactoryReference,
)
from titaninfra.config._history import parse_history_policy
from titaninfra.config._kernels import validate_rl_kernel_overrides
from titaninfra.config.agent import BaseCompactionConfig, CompactionConfig, PartialRolloutConfig
from titaninfra.config.environment import (
    _TRUSTED_IMPORT_PATH,
    FunctionEnvConfig,
    _HistoryPolicyConfig,
    validate_dataset_kwargs,
)
from titaninfra.config.expert_replay import ExpertReplayConfig
from titaninfra.config.gpu import ColocatedGPUConfig, DisjointGPUConfig, resolve_generator_slots
from titaninfra.config.gym import (
    IF_DATASET_PATH,
    IF_FACTORY_PATH,
    RL_GYM_DATASET_PATH,
    RL_GYM_FACTORY_PATH,
    IFGymConfig,
    RLGymConfig,
    normalize_trusted_path,
)
from titaninfra.config.image_budget import ImageBudgetConfig
from titaninfra.config.message_mask import MessageMaskConfig
from titaninfra.config.model import ModelConfig
from titaninfra.config.mtp import (
    DSparkConfig,
    MTPConfig,
    document_anchor_overflow,
    resolve_training_request,
    serialize_training_request,
    validate_mtp,
)
from titaninfra.config.optimizer import DistMuonConfig, MuonAdamWConfig
from titaninfra.config.placement import PlacementConfig, normalize_legacy_placement
from titaninfra.config.repetition import RepetitionDetectionConfig
from titaninfra.config.task_pair import ToolTaskPair, screened_draw_ids, uses_bound_checkpoint, validate_task_pair
from titaninfra.config.train import TrainConfig, _RolloutTrainConfig
from titaninfra.config.vllm import (
    DEFAULT_ROLLOUT_TEMPERATURE,
    DEFAULT_SERVER_MAX_MODEL_LEN,
    MAX_ROLLOUT_TEMPERATURE,
    MIN_ROLLOUT_TEMPERATURE,
    RLGeneratorConfig,
    VLLMConfig,
)
from titaninfra.data.inkling2_effort import INKLING_EFFORTS, InklingEffortName
from titaninfra.data.schema import HistoryPolicy

if TYPE_CHECKING:
    from titaninfra.config.diagnostics import RLDiagnosticsConfig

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
    "VectorEnvironmentConfig",
    "AsyncConfig",
    "PipelinedConfig",
    "PPOConfig",
    "TISConfig",
    "ScheduleMode",
    "StreamTrainingConfig",
    "SyncConfig",
    "StabilityConfig",
    "VLLMWeightConfig",
    "FunctionRubricConfig",
]


class TISConfig(ConfigModel):
    """Decoupled behavior-to-old truncated importance sampling."""

    model_config = ConfigDict(frozen=True)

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


class LengthPenaltyConfig(ConfigModel):
    """Prefer concise correct completions for a binary GRPO rubric."""

    model_config = ConfigDict(frozen=True, strict=True)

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


class GRPOConfig(ConfigModel):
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

    model_config = ConfigDict(frozen=True)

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
            "Prompt groups per draw, or eligible groups per update in async group mode. "
            "Together with group_size this determines the nominal rollout slots."
        ),
    )
    max_candidate_groups: int | None = Field(
        default=None, strict=True, ge=2, exclude_if=lambda value: value is None,
        description=(
            "Total prompt budget across the initial draw and one optional refill in synchronous stream GRPO. "
            "Must exceed num_prompts_per_step and be at most twice that target. Omit for fixed draws."
        ),
    )
    clip_epsilon: float = Field(gt=0)
    kl_coef: float = Field(ge=0)
    normalize_advantage: StrictBool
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

    @model_validator(mode="after")
    def _candidate_budget(self) -> GRPOConfig:
        if self.max_candidate_groups is not None:
            if not self.num_prompts_per_step < self.max_candidate_groups <= 2 * self.num_prompts_per_step:
                raise ValueError(
                    "max_candidate_groups requires num_prompts_per_step < max_candidate_groups "
                    "<= 2 * num_prompts_per_step"
                )
            if self.length_penalty is not None:
                raise ValueError("max_candidate_groups requires unshaped rewards. Omit length_penalty.")
        return self

    @field_validator("clip_epsilon", "kl_coef", "advantage_epsilon", mode="before")
    @classmethod
    def _reject_bool_for_floats(cls, value: Any) -> Any:
        # lax coercion would silently turn True into 1.0; numeric algorithm
        # fields must be actual numbers.
        if isinstance(value, bool):
            raise ValueError(f"value must be a number, not a boolean: {value!r}")
        return value


class _OnPolicyGroupConfig(ConfigModel):
    model_config = ConfigDict(frozen=True, strict=True)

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


class DAPOConfig(ConfigModel):
    """Token-mean Clip-Higher with GRPO group advantages."""

    model_config = ConfigDict(frozen=True, strict=True)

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


class CriticConfig(ConfigModel):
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

    model_config = ConfigDict(frozen=True)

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


class PPOConfig(ConfigModel):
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

    model_config = ConfigDict(frozen=True)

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
    normalize_advantage: StrictBool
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


_Generator = TypeVar("_Generator", RLGeneratorConfig, VLLMConfig)


class RolloutConfig(ConfigModel):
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

    model_config = ConfigDict(frozen=True, revalidate_instances="always")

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

    def apply_to_generator(self, generator: _Generator) -> _Generator:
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


_TEXT_STOPS = {"deepseek_v3": (1,), "deepseek_v4": (1,), "qwen3_5": (248046, 248044)}


class RendererConfig(ConfigModel):
    """Pure-Python family template selection for SFT/RL rendering."""

    model_config = ConfigDict(frozen=True, revalidate_instances="always")

    family: Literal["kimi_vl", "inkling2_loop", "qwen3", "deepseek_v3", "deepseek_v4", "qwen3_5"] = "kimi_vl"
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
        if self.family in _TEXT_STOPS and (
            self.system_instruction is not None or self.reasoning_effort is not None or self.image_budget is not None
        ):
            raise ValueError(f"{self.family} uses native text messages. Omit additional renderer options.")
        if self.family == "qwen3" and (self.reasoning_effort is not None or self.system_instruction is not None):
            raise ValueError("Qwen3 chat requires native messages without Inkling renderer options")
        if self.image_budget is not None:
            if self.family != "inkling2_loop":
                raise ValueError("renderer.image_budget requires the verified Inkling image budget adapter")
            from titaninfra.config.image_budget import Inkling2ImageBudgetConfig

            Inkling2ImageBudgetConfig.model_validate(self.image_budget.model_dump())
        return self

    @property
    def text_stop_token_ids(self) -> tuple[int, ...]:
        """Expected single-turn text stops. Other renderers resolve their own policies."""
        return _TEXT_STOPS.get(self.family, ())

    def image_prompt_limit(
        self, *, max_prompt_tokens: int | None, max_response_tokens: int | None, max_context_tokens: int | None
    ) -> int | None:
        """Resolve the full rendered prompt limit after reserving the response."""
        if self.image_budget is None:
            return None
        if (
            type(max_prompt_tokens) is not int
            or type(max_response_tokens) is not int
            or type(max_context_tokens) is not int
            or min(max_prompt_tokens, max_response_tokens, max_context_tokens) < 1
        ):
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


class RolloutTestConfig(ConfigModel):
    """Optional preflight rollout test, run before any training step.

    When configured, the facade rolls ``sample_count`` prompts through the
    runtime's frozen-policy rollout test (no optimizer update, no weight
    publish) and scores explicitly identified task success as ``accuracy``
    while retaining mean reward as a separate diagnostic. An accuracy at or
    above ``max_accuracy`` means the prompts cannot move the optimizer (too
    easy or already saturated): the run stops loud with manifest evidence
    before the first optimizer update. ``None`` (the default on
    :class:`RLConfig`) keeps the legacy no-preflight behavior.
    """

    model_config = ConfigDict(frozen=True)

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


class EvaluationConfig(ConfigModel):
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

    model_config = ConfigDict(frozen=True)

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
            raise ValueError(f"evaluation.dataset must be a trusted 'module:attr' import path, got {value!r}")
        return value

    @field_validator("dataset_kwargs", mode="before")
    @classmethod
    def _validate_dataset_kwargs(cls, value: Any) -> Any:
        return validate_dataset_kwargs(value)


class ScheduleMode(str, Enum):  # noqa: UP042 - Preserve the public str() representation.
    """Controller phase identifiers. Resource ownership determines the physical swap sequence."""

    STATIC_DISJOINT = "static_disjoint"
    COLOCATED_SLEEP = "colocated_sleep"
    PIPELINED = "pipelined"


class SyncConfig(ConfigModel):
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

    model_config = ConfigDict(frozen=True)

    max_consecutive_empty_steps: int = Field(default=8, strict=True, ge=1)
    zero_variance_warning_threshold: int = Field(default=4, strict=True, ge=1)
    """Consecutive zero-variance streak length that emits a warning."""


class StreamTrainingConfig(ConfigModel):
    """Accumulate ordered groups at one frozen version before a single optimizer update."""

    model_config = ConfigDict(frozen=True)

    groups_per_batch: int = Field(
        default=1,
        strict=True,
        ge=1,
        description="Groups per serial dispatch, or the ready-group threshold for early and adaptive dispatch.",
    )
    dispatch: Literal["serial", "early", "adaptive"] = Field(
        default="serial",
        description=(
            "Split after selection, overlap fixed ready batches, or use committed timing and live "
            "progress to decide when to accumulate a ready prefix."
        ),
    )
    ready_window: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        exclude_if=lambda value: value is None,
        description=(
            "Early or adaptive sync only. Allow completed groups within this many positions starting at the first "
            "unresolved prompt to run ahead of it. Omit for strict input order."
        ),
    )


class AsyncConfig(ConfigModel):
    """Bounded FIFO generation with the disjoint synchronous weight transaction."""

    model_config = ConfigDict(frozen=True)

    window_size: int = Field(default=2, strict=True, ge=1)
    max_policy_age: int = Field(default=1, strict=True, ge=0)
    stale_policy: Literal["wait", "drop", "correct"] = "wait"
    max_consecutive_empty_steps: int = Field(default=8, strict=True, ge=1)
    group_mode: StrictBool = Field(
        default=False,
        exclude_if=lambda enabled: not enabled,
        description="Count eligible GRPO groups per update instead of drawing FIFO batches.",
    )
    windowed_fifo_batches: int | None = Field(
        default=1,
        ge=1,
        strict=True,
        exclude_if=lambda span: span == 1,
        description="Selection span in prompt batches from the oldest pending group. None allows any ready group.",
    )
    checkpoint_prefetch_groups: int = Field(
        default=0,
        ge=0,
        strict=True,
        exclude_if=lambda count: count == 0,
        description=(
            "Reserve up to this many next-update prompts at a non-final save. Start their rollouts "
            "after verified publication while the save completes. Training still waits for durability."
        ),
    )
    max_lookahead_groups: int | None = Field(
        default=None,
        ge=0,
        strict=True,
        exclude_if=lambda count: count is None,
        description=(
            "Extra groups allowed to start beyond one update's target before publication. Rejections release slots "
            "immediately. Omit to allow the full buffer. After publication, checkpoint prefetch uses the next "
            "update's budget."
        ),
    )

    @model_validator(mode="after")
    def _validate_group_window(self) -> AsyncConfig:
        if not self.group_mode and self.windowed_fifo_batches != 1:
            raise ValueError("windowed_fifo_batches requires group_mode=True")
        if self.checkpoint_prefetch_groups and not self.group_mode:
            raise ValueError("checkpoint_prefetch_groups requires group_mode=True")
        if not self.group_mode and self.max_lookahead_groups is not None:
            raise ValueError("max_lookahead_groups requires group_mode=True")
        if self.group_mode and (self.stale_policy != "drop" or self.max_policy_age > 1):
            raise ValueError("group_mode requires stale_policy='drop' and max_policy_age <= 1")
        return self

    @property
    def effective_window(self) -> int:
        if self.stale_policy == "wait":
            return min(self.window_size, self.max_policy_age + 1)
        return self.window_size

    def group_launch_limit(self, prompts: int) -> int:
        capacity = prompts * self.effective_window
        if self.checkpoint_prefetch_groups > min(prompts, capacity - prompts):
            raise ValueError("checkpoint_prefetch_groups must fit one update and the spare group buffer")
        if self.max_lookahead_groups is None:
            return capacity
        limit = prompts + self.max_lookahead_groups
        if limit > capacity:
            raise ValueError("max_lookahead_groups cannot exceed the group buffer capacity beyond one update")
        return limit

    def validate_algorithm(
        self,
        algorithm: (
            GRPOConfig | PPOConfig | DAPOConfig | DrGRPOConfig | GSPOConfig
            | CISPOConfig | IcePopConfig | DPPOConfig
        ),
    ) -> None:
        if self.group_mode:
            self.group_launch_limit(algorithm.num_prompts_per_step)
        if (
            self.stale_policy == "correct"
            and algorithm.off_policy_correction is None
            and getattr(algorithm, "tis", None) is None
        ):
            raise ValueError("stale_policy='correct' requires algorithm.off_policy_correction or algorithm.tis")


class PipelinedConfig(ConfigModel):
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

    model_config = ConfigDict(frozen=True)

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


class StabilityConfig(ConfigModel):
    """Consistency gate thresholds; the recipe must state them explicitly."""

    model_config = ConfigDict(frozen=True)

    mode: Literal["strict_native", "freeze_policy", "replay_rollout"] = "strict_native"
    max_abs_logprob_diff: float = Field(ge=0, allow_inf_nan=False)
    max_k3_kl: float = Field(ge=0, allow_inf_nan=False)


class VLLMWeightConfig(ConfigModel):
    """Official vLLM weight-transfer data-plane selection.

    Dense NCCL remains the default; sparse checkpoint patches are opt-in.
    """

    model_config = ConfigDict(frozen=True)

    backend: Literal["nccl", "sparse_nccl"] = "nccl"
    verification_mode: Literal["full", "sampled"] = "full"
    full_checksum_mode: Literal["stock", "profile", "pinned", "paired"] = Field(
        default="stock",
        exclude_if=lambda value: value == "stock",
        description=(
            "Complete per-worker SHA-256 readback. Stock uses vLLM. Profile times blocking copies. "
            "Pinned overlaps copies with hashing. Paired uses the same buffers and one additional CPU thread "
            "to hash two distinct keys concurrently when possible. All non-stock modes require full verification. "
            "Joint Mini DSpark uses this same mode during warm initialization and online publication."
        ),
    )
    full_checksum_buffer_mib: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        le=64,
        exclude_if=lambda value: value is None,
        description="Size of each of two host buffers per worker in pinned and paired modes. Defaults to 16 MiB each.",
    )
    full_verify_interval: int = Field(default=20, strict=True, ge=1)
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
        if self.full_checksum_buffer_mib is not None and self.full_checksum_mode not in ("pinned", "paired"):
            raise ValueError("weights.full_checksum_buffer_mib requires full_checksum_mode='pinned' or 'paired'")
        return self


class FunctionRubricConfig(ConfigModel):
    """Trusted reward function given as an explicit import path."""

    model_config = ConfigDict(frozen=True)

    fn: RewardReference = Field(min_length=1)

    @field_validator("fn", mode="before")
    @classmethod
    def _normalize_gym_fn_path(cls, value: Any) -> Any:
        # Legacy titaninfra.rl.{rl_gym,if_gym} reward paths in historical
        # recipes normalize to the canonical titaninfra.rl.gym home.
        return normalize_trusted_path(value)

    @field_validator("fn")
    @classmethod
    def _validate_fn_path(cls, value: str) -> str:
        if not _TRUSTED_IMPORT_PATH.fullmatch(value):
            raise ValueError(f"rubric.fn must be a trusted 'module:attr' import path, got {value!r}")
        return value


class RewardTermConfig(ConfigModel):
    """One per-sibling reward term: a trusted function and its explicit weight.

    ``fn`` is a trusted ``"module:attr"`` import path resolved on the rollout
    worker. ``weight`` is a required finite positive number; the composite
    normalization (``weight_sum``) never invents a default weight.
    """

    model_config = ConfigDict(frozen=True)

    fn: RewardTermReference = Field(min_length=1)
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


class GroupTermConfig(ConfigModel):
    """The group-level reward term: a trusted function and its explicit weight.

    The function scores the whole sibling group at once and returns one
    output per rollout — a reward exactly for the scoreable siblings and
    ``None`` for the rest.
    """

    model_config = ConfigDict(frozen=True)

    fn: GroupRewardReference = Field(min_length=1)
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


class CompositeRubricConfig(ConfigModel):
    """Weighted composition of per-sibling reward terms and one group term.

    ``normalize="weight_sum"`` is a required explicit selection: every
    weight is divided by the total weight sum, and at least one per-sibling
    term or the group term must be present. The merged evidence uses each
    normalized path as a key, so all term and group paths must be unique.
    """

    model_config = ConfigDict(frozen=True)

    terms: tuple[RewardTermConfig, ...] = ()
    group: GroupTermConfig | None = None
    normalize: Literal["weight_sum"]

    @model_validator(mode="after")
    def _validate_nonempty(self) -> CompositeRubricConfig:
        if not self.terms and self.group is None:
            raise ValueError("composite rubric requires at least one term or group")
        return self

    @model_validator(mode="after")
    def _validate_unique_paths(self) -> CompositeRubricConfig:
        paths = set()
        for term in self.terms:
            if term.fn in paths:
                raise ValueError(f"composite rubric term paths must be unique, got duplicate {term.fn!r}")
            paths.add(term.fn)
        if self.group is not None and self.group.fn in paths:
            raise ValueError(
                f"composite rubric group fn must differ from every term fn, got duplicate {self.group.fn!r}"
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

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    factory: str
    require_session_score: bool = Field(default=False, strict=True)
    max_turns: int = Field(default=2, strict=True, ge=1, le=8)
    max_context_tokens: int = Field(..., ge=1, strict=True)
    history_policy: _HistoryPolicyConfig = None
    compaction: CompactionConfig | None = None
    partial_rollout: PartialRolloutConfig = PartialRolloutConfig()
    turn_ledger: str | None = Field(
        default=None, min_length=1, pattern=r"\S", description="Run-scoped shared SQLite path",
    )

    @field_validator("history_policy", mode="before")
    @classmethod
    def _validate_history_policy(cls, value: Any) -> HistoryPolicy | None:
        return parse_history_policy(value)

    @field_serializer("history_policy", when_used="json-unless-none")
    def _serialize_history_policy(self, value: HistoryPolicy | None) -> dict[str, Any] | None:
        import msgspec

        return msgspec.to_builtins(value) if value is not None else None

    @field_validator("compaction", mode="before")
    @classmethod
    def _upcast_base_compaction(cls, value: Any) -> Any:
        if isinstance(value, BaseCompactionConfig) and not isinstance(value, CompactionConfig):
            return CompactionConfig(**value.model_dump())
        return value

    @model_validator(mode="after")
    def _check_compaction(self) -> MessageEnvironmentConfig:
        if self.compaction is not None:
            self.compaction.check_budget(
                self.max_turns, self.max_context_tokens, has_history_policy=self.history_policy is not None,
            )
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
            raise ValueError(f"environment.factory must be a trusted 'module:attr' import path, got {value!r}")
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


class VectorEnvironmentConfig(MessageEnvironmentConfig):
    """A persistent simulator per dedicated GPU, shared by isolated message sessions.

    The actor constructs the simulator after binding its device. Slot capacity
    bounds active sessions independently of the number of siblings in a GRPO
    update. Only a verified private session score supplies the training reward.
    """

    # The constructor also accepts an importable function. Validation stores a
    # string on this frozen model, preserving MessageEnvironmentConfig.factory.
    factory: VectorFactoryReference = Field(  # pyright: ignore[reportIncompatibleVariableOverride]
        description="Importable factory or trusted module:attr path. The actor calls factory(device, capacity).",
    )
    num_envs_per_worker: int = Field(
        strict=True, ge=1, description="Required positive number of independent simulator slots per environment GPU.",
    )
    batch_wait_seconds: float = Field(
        default=0.002, strict=True, ge=0, allow_inf_nan=False,
        description="Maximum wait for a ready batch in seconds. Zero dispatches immediately. Defaults to 0.002.",
    )
    # This frozen field narrows the parent bool to the only safe vector mode.
    require_session_score: Literal[True] = Field(  # pyright: ignore[reportIncompatibleVariableOverride]
        default=True, description="Always require a verified session score before admitting a trajectory.",
    )

    @field_validator("require_session_score", mode="before")
    @classmethod
    def _require_private_score(cls, value: object) -> Literal[True]:
        if value is not True:
            raise ValueError("VectorEnvironmentConfig requires require_session_score=True")
        return True

    @model_validator(mode="after")
    def _validate_vector_session(self) -> VectorEnvironmentConfig:
        if self.factory in (RL_GYM_FACTORY_PATH, IF_FACTORY_PATH):
            raise ValueError("environment.factory must construct a VectorEnv, not a scalar gym environment")
        if self.compaction is not None:
            raise ValueError("VectorEnvironmentConfig does not support compaction")
        if self.turn_ledger is not None:
            raise ValueError("turn_ledger cannot restore a live simulator session or its private score")
        if self.partial_rollout.mixed_version_policy != "reject":
            raise ValueError("VectorEnvironmentConfig requires partial_rollout.mixed_version_policy='reject'")
        return self


def _gym_dataset_kwargs(data: dict[str, Any], gym: RLGymConfig | IFGymConfig) -> dict[str, Any]:
    serialized = gym.model_dump(mode="json")
    if "dataset_kwargs" not in data:
        return serialized
    supplied = data["dataset_kwargs"]
    if supplied != serialized:
        raise ValueError(
            "environment.dataset_kwargs is derived from environment.gym; "
            "do not provide a conflicting second task configuration"
        )
    # Dict equality treats False, 0.0 and 0 as the same seed. Check the
    # supplied types before replacing a redundant copy with the canonical one.
    try:
        type(gym).model_validate(supplied)
    except ValidationError as exc:
        raise ValueError(f"environment.dataset_kwargs must match environment.gym field types: {exc}") from exc
    return serialized


class RLGymEnvironmentConfig(MessageEnvironmentConfig):
    """Fixed-batch project-owned tasks with one serialized generation config."""

    dataset: Literal["titaninfra.rl.gym:rl_gym_dataset"] = RL_GYM_DATASET_PATH
    factory: Literal["titaninfra.rl.gym:make_rl_gym_environment"] = RL_GYM_FACTORY_PATH
    dataset_mode: Literal["fixed_batch"] = "fixed_batch"
    gym: RLGymConfig = Field(default_factory=RLGymConfig)

    def _updated_fields(self, update: Mapping[str, Any]) -> dict[str, Any]:
        values = super()._updated_fields(update)
        if "gym" in update and "dataset_kwargs" not in update:
            values.pop("dataset_kwargs", None)
        return values

    @model_validator(mode="before")
    @classmethod
    def _serialize_gym_dataset_kwargs(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        gym = RLGymConfig.model_validate(data.get("gym", {}))
        data["dataset_kwargs"] = _gym_dataset_kwargs(data, gym)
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

    dataset: Literal["titaninfra.rl.gym:if_gym_dataset"] = IF_DATASET_PATH
    factory: Literal["titaninfra.rl.gym:make_if_environment"] = IF_FACTORY_PATH
    dataset_mode: Literal["fixed_batch"] = "fixed_batch"
    gym: IFGymConfig = Field(default_factory=IFGymConfig)

    def _updated_fields(self, update: Mapping[str, Any]) -> dict[str, Any]:
        values = super()._updated_fields(update)
        if "gym" in update:
            for name in ("dataset_kwargs", "max_turns"):
                if name not in update:
                    values.pop(name, None)
        return values

    @model_validator(mode="before")
    @classmethod
    def _derive_gym_fields(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        gym = IFGymConfig.model_validate(data.get("gym", {}))
        data["dataset_kwargs"] = _gym_dataset_kwargs(data, gym)
        derived_turns = gym.max_turns
        # Keep explicit inputs intact for the inherited strict integer validator.
        max_turns = data.setdefault("max_turns", derived_turns)
        if max_turns != derived_turns:
            raise ValueError(
                "environment.max_turns is derived from environment.gym.source "
                f"({gym.source!r} requires {derived_turns} turns); got a "
                f"conflicting explicit max_turns={max_turns!r}"
            )
        return data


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


def _has_mtp_layers(model: ModelConfig) -> bool:
    return bool(getattr(model, "num_mtp_layers", 0) or getattr(model, "mtp_layers", None))


class RLConfig(ConfigModel):
    """Root public recipe for P2 synchronous RL.

    The public recipe accepts :class:`ModelConfig` and :class:`TrainConfig`.
    Binding rollout input preserves the caller's ordinary training settings.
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
    payload cannot bypass them), the CPU-actor
    :class:`ActorEnvironmentConfig` (a bounded multi-turn message environment
    with a required ``workers >= 1`` opt-in whose sessions run on a dedicated
    CPU actor mesh; the pinned RLGym paths are admitted here under the same
    root invariants, so the gym ``MessageEnv`` runs behind the environment
    actor unchanged), or :class:`VectorEnvironmentConfig` for synchronous
    text GRPO with dedicated simulator GPUs. All message branches share
    the same rollout budgets.
    Periodic evaluation is optional. Select diagnostic artifacts through
    ``train.logging.rl``. Raw rollout export is off by default.
    """

    # The recipe is frozen, but users can still edit its model and train
    # objects. Recheck parent constraints when a recipe is passed back in.
    model_config = ConfigDict(frozen=True, revalidate_instances="always")

    model: ModelConfig
    train: TrainConfig
    flex_attention_autotune: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value,
        description=(
            "Keep RL FlexAttention compiled and skip expensive per-shape kernel searches by default. "
            "True uses TorchTitan's full autotuning for repeated shapes. Requires model.attn_backend='flex' "
            "and deterministic_training=False. Independent of model.compile and vLLM."
        ),
    )
    deterministic_training: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value,
        description=(
            "Enable TorchTitan strict deterministic training and bind Mini projected FlexAttention to its "
            "deterministic compiler options. Requires an explicit train.seed, synchronous Mini GRPO, "
            "and model.compile=False. Default false. Does not control vLLM sampling or dispatch."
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
            "differentiable FP32 scalar per route. Restricted to synchronous single-turn standard EP8 AdamW "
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
            "Supports standard EP or Mini/Kimi-VL DeepEP with ordered replay. Incompatible with Muon QK-Clip. "
            "Disables fixed training graphs. "
            "Requires sync or Kimi-VL async group mode with ordered replay, token-mean GRPO without TIS or MTP, "
            "TP=CP=PP=1 and local_batch_size=1."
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
    algorithm: GRPOConfig | PPOConfig | DAPOConfig | DrGRPOConfig | GSPOConfig | CISPOConfig | IcePopConfig | DPPOConfig
    environment: (
        FunctionEnvConfig
        | RLGymEnvironmentConfig
        | IFEnvironmentConfig
        | MessageEnvironmentConfig
        | ActorEnvironmentConfig
        | VectorEnvironmentConfig
    )
    rubric: FunctionRubricConfig | CompositeRubricConfig
    task_pair: ToolTaskPair | None = Field(default=None, exclude_if=lambda value: value is None)
    rollout: RolloutConfig
    resources: ColocatedGPUConfig | DisjointGPUConfig = Field(discriminator="placement")
    placement: PlacementConfig | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description=(
            "Optional explicit T/G/S/E placement request for CPU preflight. Until a runtime binding is verified, "
            "it must describe the same single-host ownership as the legacy resources field. None keeps the "
            "existing resources behavior."
        ),
    )
    speculative: DSparkConfig | MTPConfig | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Train native MTP heads or an independent DSpark decoder. Configure generation separately.",
    )
    mtp: MTPConfig | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Historical spelling of speculative. Omit when using the typed request.",
    )
    generator: RLGeneratorConfig
    weights: VLLMWeightConfig
    schedule: SyncConfig | PipelinedConfig | AsyncConfig = Field(
        description=(
            "Control how rollout generation, policy updates and weight publication overlap. Choose "
            "SyncConfig, PipelinedConfig or AsyncConfig. Configure learning rates separately in train.scheduler."
        ),
    )
    stream_training: StreamTrainingConfig | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Split admitted groups into ordered gradient batches. Omit for one whole-batch call.",
    )
    stability: StabilityConfig
    rollout_test: RolloutTestConfig | None = None
    """Optional preflight rollout test; ``None`` keeps the legacy no-preflight
    behavior."""
    evaluation: EvaluationConfig | None = None
    """Optional periodic fixed-sample evaluation under the frozen policy;
    ``None`` keeps the legacy no-evaluation behavior."""

    @property
    def physical_schedule(self) -> ScheduleMode:
        """Weight-swap phases shared by validation and runtime provisioning."""
        if self.resources.is_colocated:
            return ScheduleMode.COLOCATED_SLEEP
        return ScheduleMode.STATIC_DISJOINT

    def generator_for_replica(self, index: int = 0) -> VLLMConfig:
        """Bind one server's budget and sleep capability before assigning its endpoint."""
        validate_rl_kernel_overrides(self)
        placement = self.resources
        return VLLMConfig(
            **self.generator.model_dump(),
            gpu_memory_utilization=placement.gpu_memory_for_replica(index),
            enable_sleep_mode=placement.is_colocated,
            sleep_level=placement.sleep_level if isinstance(placement, ColocatedGPUConfig) else 1,
            sleep_preserve_parameter_names=placement.sleep_preserve_parameter_names,
            sleep_mode_offload_cudagraph=(
                placement.sleep_mode_offload_cudagraph if isinstance(placement, ColocatedGPUConfig) else False
            ),
        )

    def _validate_placement(self) -> None:
        if self.placement is not None and self.placement != normalize_legacy_placement(self.resources):
            raise ValueError(
                "placement must match the single-host ownership normalized from resources until explicit "
                "placement is supported by runtime launch and recovery"
            )
        if isinstance(self.environment, VectorEnvironmentConfig):
            self._validate_vector_environment()
        elif isinstance(self.resources, DisjointGPUConfig) and self.resources.environment_gpus:
            raise ValueError("resources.environment_gpus must be zero without a VectorEnvironmentConfig")
        if not isinstance(self.resources, ColocatedGPUConfig):
            return
        if isinstance(self.schedule, AsyncConfig):
            raise ValueError(
                "AsyncConfig requires resources=DisjointGPUConfig(...). Shared GPUs require SyncConfig() "
                "or PipelinedConfig(max_policy_age=0, overlap='dcp_save')."
            )
        if isinstance(self.schedule, PipelinedConfig) and self.schedule.max_policy_age:
            raise ValueError(
                "schedule.max_policy_age=1 with overlap='train' requires resources=DisjointGPUConfig(...). "
                "For shared GPUs set max_policy_age=0 and overlap='dcp_save'."
            )
        if self.resources.sleep_level == 2 and not (
            self.generator.inkling2_dspark == "factory"
            and self.resources.sleep_preserve_parameter_names == ["visual.*", "draft.*"]
            and self.weights.verification_mode == "full"
        ):
            raise ValueError(
                "resources.sleep_level=2 requires Mini factory DSpark with "
                "resources.sleep_preserve_parameter_names=['visual.*', 'draft.*'] and "
                "weights.verification_mode='full'. Use resources.sleep_level=1 to disable level-2 retention."
            )

    def _validate_vector_environment(self) -> None:
        if not isinstance(self.resources, DisjointGPUConfig) or self.resources.environment_gpus < 1:
            raise ValueError("VectorEnvironmentConfig requires DisjointGPUConfig with environment_gpus > 0")
        if not isinstance(self.schedule, SyncConfig) or not isinstance(self.algorithm, GRPOConfig):
            raise ValueError("VectorEnvironmentConfig requires SyncConfig and GRPOConfig")
        if self.generator.image_inputs:
            raise ValueError("VectorEnvironmentConfig requires text observations with generator.image_inputs=False")
        if self.task_pair is not None:
            raise ValueError("VectorEnvironmentConfig does not support task_pair")
        # Message rollouts take the verified score before invoking a fallback
        # function. Group scoring and repetition stops can replace it.
        if not isinstance(self.rubric, FunctionRubricConfig):
            raise ValueError("VectorEnvironmentConfig requires a FunctionRubricConfig placeholder for session scoring")
        if self.rollout.repetition_detection is not None:
            raise ValueError("rollout.repetition_detection would bypass the required session score")
        if self.algorithm.length_penalty is not None:
            raise ValueError("algorithm.length_penalty would change the simulator's session score")

    @classmethod
    def from_manifest(
        cls, fields: Mapping[str, Any], *, model_execution: Mapping[str, object] | None = None
    ) -> RLConfig:
        """Read a verified historical RL recipe without changing its archived identity.

        Verify and remove the envelope's sha256 before calling this reader. Only
        the saved placement, monitoring, model and train sections have explicit migrations. Validate
        the resulting recipe against all current RL constraints. Supply
        model_execution from the same run.json for ambiguous factory choices.
        """
        from titaninfra.config._gpu_manifest import migrate_gpu_manifest

        data = migrate_gpu_manifest(fields)
        model = data.get("model")
        if isinstance(model, ModelConfig):
            model = model.model_dump(mode="json")
        if isinstance(model, Mapping):
            data["model"] = ModelConfig.from_manifest(model, model_execution=model_execution)
        train = data.get("train")
        if isinstance(train, Mapping):
            # RL has always selected the loss from algorithm.num_loss_chunks.
            # An archived ordinary CE switch never enabled policy chunking.
            if train.get("chunked_loss") is True:
                train = {**train, "chunked_loss": False}
            # The original Mini visual controller switched the full MuonAdamW
            # recipe to AdamW, leaving the inactive matrix rate in its archive.
            # TrainConfig still checks the complete block and all other values.
            saved_model = data.get("model")
            if (
                isinstance(saved_model, ModelConfig)
                and saved_model.name == "inkling2_loop/Mini"
                and saved_model.freeze_expert_bias
                and train.get("optimizer_name") == "AdamW"
                and train.get("global_batch_size") == 8
                and train.get("freeze_params") == ["vision_encoder"]
                and train.get("muon_lr") == 1e-4
            ):
                train = {**train, "muon_lr": MuonAdamWConfig.model_fields["muon_lr"].default}
            if "diagnostics" in data:
                from titaninfra.config._monitoring_manifest import migrate_monitoring

                train = migrate_monitoring(train, rl=data.pop("diagnostics"))
            data["train"] = _RolloutTrainConfig.from_manifest(train)
        return cls.model_validate(data)

    @field_validator("train", mode="before")
    @classmethod
    def _bind_rollout_input(cls, train: Any) -> Any:
        if isinstance(train, TrainConfig) and train.requires_loss_token_cursor:
            raise ValueError("A historical loss_tokens training cursor cannot be used for RL rollouts.")
        if isinstance(train, TrainConfig) and not isinstance(train, _RolloutTrainConfig):
            # Reproduce the same explicit inputs as a validated nested edit.
            # In particular the default streaming worker must not become explicit.
            train = train._updated_fields({})
        if isinstance(train, Mapping):
            train = _RolloutTrainConfig.model_validate(train)
        if isinstance(train, _RolloutTrainConfig):
            # Validation can reuse typed optimizer and scheduler instances.
            # Isolate the training section once at binding and keep field provenance.
            return train.model_copy(deep=True)
        return train

    @model_serializer(mode="wrap")
    def _serialize_recipe(self, handler):
        values = handler(self)
        serialize_training_request(self, values)
        if self.rollout.effort is not None and "renderer" in values:
            # The typed rollout keeps the original name or value. Reconstruct
            # the resolved template control on load without a second input.
            values["renderer"].pop("reasoning_effort", None)
        return values

    def _updated_fields(self, update: Mapping[str, Any]) -> dict[str, Any]:
        """Refresh derived mirrors while keeping all updates subject to recipe validation."""
        values = super()._updated_fields(update)
        if "rollout" in update:
            # A partial generator edit may accompany rollout edits. Only compare
            # mirrors supplied in this edit, never the previous derived values.
            rollout = values["rollout"]
            generator = update.get("generator", {})
            if isinstance(generator, dict) and isinstance(rollout, RolloutConfig):
                mirrors = rollout.sampling_params()
                if self.rollout.repetition_detection is not None or rollout.repetition_detection is not None:
                    mirrors["repetition_detection"] = rollout.repetition_detection
                values["generator"] = values["generator"].model_copy(
                    update={key: value for key, value in mirrors.items() if key not in generator}
                )
            renderer = update.get("renderer", {})
            if (
                isinstance(renderer, dict) and "reasoning_effort" not in renderer
                and (
                    self.rollout.effort is not None
                    or isinstance(rollout, RolloutConfig) and rollout.effort is not None
                )
            ):
                values["renderer"] = values.get("renderer", self.renderer).model_dump(
                    exclude={"reasoning_effort"}, exclude_unset=True,
                )
        return values

    def _resolve_policy_replay(self) -> None:
        """Resolve model-dependent defaults before checking any incompatible modes."""
        original = self.algorithm.expert_replay
        spec = original.resolve_policy(self.model)
        if self.model.name == "kimi_k2_7/Kimi-VL-A3B" and self.model.ep_backend == "deepep":
            if not isinstance(self.algorithm, GRPOConfig) or not spec.enabled:
                raise ValueError("Kimi-VL DeepEP requires GRPO with ordered expert replay")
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
            generator = RLGeneratorConfig.model_validate({**self.generator.model_dump(exclude_unset=True), **changes})
            object.__setattr__(self, "generator", generator)

    @model_validator(mode="after")
    def _validate_recipe(self) -> RLConfig:
        """Keep the first error stable and resolve each derived value before its consumers."""
        resolve_training_request(self)
        self._validate_placement()
        self._validate_candidate_groups()
        self._resolve_text_freeze()
        self._validate_trainer()
        self._resolve_policy_replay()
        self._validate_execution()
        diagnostics = self._validate_logging()
        self._resolve_renderer_effort()
        self._validate_rollout_modes()
        self._validate_determinism()
        self._validate_inkling2_probes(diagnostics)
        self._validate_draft_publication()
        self._validate_mtp()
        self._validate_packing(diagnostics)
        self._validate_importance_sampling()
        self._validate_stream_training(diagnostics)
        self._validate_pipelined_schedule()
        self._validate_critic()
        self._validate_batch_geometry()
        self._validate_evaluation_and_recovery()
        self._validate_objective()
        self._validate_sampling_support()
        self._resolve_generator_sampling()
        self._validate_initial_policy()
        self._validate_environment()
        return self

    def _validate_candidate_groups(self) -> None:
        if isinstance(self.algorithm, GRPOConfig) and self.algorithm.max_candidate_groups is not None:
            if (
                not isinstance(self.schedule, SyncConfig)
                or isinstance(self.environment, MessageEnvironmentConfig)
                or self.environment.max_turns != 1
                or self.environment.dataset_mode != "stream"
                or not isinstance(self.rubric, FunctionRubricConfig)
            ):
                raise ValueError(
                    "algorithm.max_candidate_groups requires SyncConfig, single-turn FunctionEnvConfig "
                    "with dataset_mode='stream' and FunctionRubricConfig."
                )

    def _resolve_text_freeze(self) -> None:
        """Keep omitted vision weights out of the text policy optimizer."""
        from titaninfra.planning.ownership import RL_VISION_ROOTS

        if self.renderer.family not in _TEXT_STOPS or self.renderer.family != self.model.family:
            return
        if self.model.family == "qwen3_5":
            # The bound training section is isolated from the caller's TrainConfig.
            if "freeze_params" not in self.train.model_fields_set:
                self.train.freeze_params = ["vision_encoder"]
            elif self.train.freeze_params != ["vision_encoder"]:
                raise ValueError("Qwen3.5 text RL requires train.freeze_params=['vision_encoder']")
        elif any(name in RL_VISION_ROOTS for name in self.train.freeze_params or ()):
            raise ValueError("DeepSeek text RL has no vision encoder. Remove vision rules from train.freeze_params.")

    def _validate_trainer(self) -> None:
        from titaninfra.config._dist_muon import validate_muon_layout
        from titaninfra.config._pipeline import validate_rl_mesh

        # A nested optimizer can be edited after the rollout input is bound.
        # Recheck the train-level invariants before admitting this recipe.
        _RolloutTrainConfig.model_validate(self.train)
        trainer_mesh = validate_rl_mesh(self)
        self._validate_training_inputs()
        dist_muon = validate_muon_layout(self.train, self.model, rl_dp_shard=trainer_mesh["dp_shard"])
        if dist_muon is not None:
            family = "Kimi-VL" if dist_muon.layout == "kimi_vl" else "Mini"
            if not isinstance(self.algorithm, GRPOConfig):
                raise ValueError(f"{family} DistMuon RL requires GRPO")
            if self.generator.image_inputs and dist_muon.layout == "kimi_vl":
                self._validate_kimi_image_dist_muon(self.algorithm)
            if self.train.exclude_from_loading or self.train.last_save_model_only or self.train.last_save_in_hf:
                raise ValueError(f"{family} DistMuon GRPO requires full optimizer and scheduler checkpoint state")
        self.train.validate_qk_clip(self.model)

    def _validate_kimi_image_dist_muon(self, algorithm: GRPOConfig) -> None:
        # The general image gate also checks compaction, CP and replay. Only
        # language weights are published, so both frozen modules must survive reload.
        if (
            self.renderer.family != "kimi_vl"
            or not isinstance(self.environment, MessageEnvironmentConfig)
            or self.environment.max_turns != 1
            or not isinstance(self.schedule, SyncConfig)
            or self.stream_training is not None
            or algorithm.tis is not None
            or algorithm.loss_reduction != "token_mean"
        ):
            raise ValueError(
                "Kimi-VL image DistMuon requires single-turn synchronous message GRPO "
                "with whole-batch token-mean updates and no TIS"
            )
        if (
            self.model.ep_backend != "standard"
            or self.model.attn_backend != "flex"
            or self.model.attn_mask_type != "block_causal"
            or self.packed_trim_alignment is not None
        ):
            raise ValueError(
                "Kimi-VL image DistMuon requires standard EP, block-causal FlexAttention "
                "and no packed_trim_alignment to preserve native QK-Clip statistics"
            )
        preserved = self.resources.serving_preserve_parameter_globs("kimi_vl")
        if self.weights.backend != "nccl" or sorted(self.resources.sleep_preserve_parameter_names) != sorted(preserved):
            raise ValueError(
                "Kimi-VL image DistMuon requires NCCL and resources.sleep_preserve_parameter_names="
                f"{preserved!r} to preserve the frozen vision tower and projector"
            )

    def _validate_training_inputs(self) -> None:
        if "train_state" in self.train.exclude_from_loading:
            raise ValueError(
                "RL cannot exclude train_state from train.exclude_from_loading. "
                "Restore the optimizer step together with the policy version and data cursor."
            )
        self.train.validate_optimizer_precision(self.model.param_dtype)
        # Full historical manifests include the ordinary validator's inactive defaults.
        if (
            self.train.val_streams is not None
            or self.train.eval_freq != TrainConfig.model_fields["eval_freq"].default
            or self.train.eval_steps != TrainConfig.model_fields["eval_steps"].default
        ):
            raise ValueError(
                "RL does not use train.val_streams, train.eval_freq or train.eval_steps. "
                "Omit these settings and configure RLConfig.evaluation."
            )
        if self.train.shuffle or self.train.shuffle_seed != TrainConfig.model_fields["shuffle_seed"].default:
            raise ValueError(
                "RL does not use train.shuffle or train.shuffle_seed. "
                "Omit both settings and configure sample order in the environment dataset."
            )
        if self.train.neftune_noise_alpha is not None:
            raise ValueError(
                "RL does not install the NEFTune embedding hook. Set train.neftune_noise_alpha=None."
            )
        if self.train.chunked_loss:
            raise ValueError(
                "RL requires train.chunked_loss=False and train.loss_num_chunks=1. "
                "Set algorithm.num_loss_chunks to control policy loss chunking."
            )
        validate_rl_kernel_overrides(self)
        if self.train.moe_bias_schedule is not None:
            raise ValueError(
                "RL does not run the ordinary MoE calibration or freeze schedule. Set train.moe_bias_schedule=None."
            )

    def _validate_execution(self) -> None:
        from titaninfra.config._execution import resolve_execution
        from titaninfra.config._pipeline import validate_pipeline_batch
        from titaninfra.config._regions import validate_region_training

        # Exercise the same sleep and DSpark constraints as the standalone backend.
        self.generator_for_replica()
        resolve_execution(self.train, self.model, rl=self)
        validate_pipeline_batch(self.model, self.train, stage="rl")
        validate_region_training(self.model, self.train, stage="rl")
        _validate_rl_vision_training(self.model, self.train)

    def _validate_logging(self) -> RLDiagnosticsConfig:
        from titaninfra.config.schedule import resolve_schedule

        policy = resolve_schedule(self.train, rl=True)
        if policy.rl.rollout_lance and self.algorithm.expert_replay.enabled:
            raise ValueError("train.logging.rl.rollout_lance cannot store expert_replay routes")
        if policy.rl.spec_decode_metrics:
            if self.generator.inkling2_dspark is None:
                raise ValueError("train.logging.rl.spec_decode_metrics requires generator.inkling2_dspark")
            if not policy.rl.needs_rollout_groups:
                raise ValueError("train.logging.rl.spec_decode_metrics requires record_rollouts or rollout_parquet")
        periodic = policy.diagnostics
        for name in ("moe_health", "sv_entropy", "weight_norm"):
            if getattr(periodic, name).enabled:
                raise ValueError(f"unsupported RL diagnostics: {name}")
        if policy.profiling.kineto or policy.profiling.memory_snapshot or policy.profiling.nsys_moe:
            raise ValueError("unsupported RL profiling in train.logging.profiling")
        return policy.rl

    def _resolve_renderer_effort(self) -> None:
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

    def _validate_mini_image_grpo(self) -> None:
        """Require the finite Base input contract and the qualified trainer and serving layout."""
        algorithm, env = self.algorithm, self.environment
        if (
            type(env) is not MessageEnvironmentConfig
            or screened_draw_ids(self) is None
            or env.max_turns != 1
            or env.compaction is not None
            or self.stream_training is not None
            or self.rollout_test is not None
            or not isinstance(algorithm, GRPOConfig)
            or algorithm.tis is not None
            or algorithm.off_policy_correction is not None
            or algorithm.loss_reduction != "token_mean"
            or self.rollout.message_mask is not None
        ):
            raise ValueError("inkling2_loop image_inputs requires single-turn, fixed-draw Mini Base message GRPO")
        # A second worker layout needs ordered R3 replay, publication and
        # recovery across empty draws. Equal rollout slot counts are insufficient.
        if (algorithm.num_prompts_per_step, algorithm.group_size) != (4, 4):
            raise ValueError("Mini Base image workers require 4 prompts and 4 replies per prompt")
        if (
            self.generator.stop_token_ids != (199999,)
            or self.renderer.reasoning_effort is not None
            or self.renderer.system_instruction is not None
            or self.rollout.effort is not None
            or self.generator.inkling2_dspark is not None
            or self.inkling2_pre_w2
        ):
            raise ValueError("Mini Base requires EOS 199999, no Chat controls, pre-W2 or speculative draft serving")
        if (
            not isinstance(self.train.optimizer, DistMuonConfig)
            or self.train.freeze_params != ["vision_encoder"]
            or self.train.vision_training is not None
            or not self.model.freeze_expert_bias
            or self.model.freeze_router
            or self.model.compile
            or self.model.ep_backend != "standard"
            or self.model.attn_backend != "flex"
            or self.model.attn_mask_type != "block_causal"
            or (self.model.dp_replicate, self.model.dp_shard, self.model.ep) != (1, 8, 8)
            or (self.model.tp, self.model.cp, self.model.pp) != (1, 1, 1)
            or not algorithm.expert_replay.enabled
            or not self.generator.inkling2_r3_cache_isolation
        ):
            raise ValueError("Mini Base image GRPO requires native DP8/EP8 DistMuon, frozen vision and ordered R3")
        if (
            not self.generator.enforce_eager
            or self.generator.async_scheduling
            or self.generator.inkling2_single_decode_split
            or not self.resources.is_colocated
            or self.resources.sleep_level != 1
        ):
            raise ValueError("Mini Base requires synchronous eager serving, no decode split and sleep level 1")
        checkpoint = self.train.logging.checkpoint
        if (
            self.resources.generator_gpus != 8
            or self.resources.trainer_gpus != 8
            or list(self.resources.sleep_preserve_parameter_names) != ["visual.*"]
            or not self.weights.match_inkling2_hf_export_dtypes
            or self.weights.verification_mode != "full"
            or not self.train.logging.save_weights
            or checkpoint is None
            or not checkpoint.save_last
        ):
            raise ValueError("Mini Base requires eight colocated replicas, full HF verification and final checkpoint")

    def _validate_rollout_modes(self) -> None:
        if self.renderer.family in _TEXT_STOPS or (
            self.model.family in _TEXT_STOPS and self.mtp is not None and not self.mtp.detached
        ):
            if self.renderer.family != self.model.family:
                raise ValueError(f"renderer.family must match model family {self.model.family!r}")
            if self.generator.stop_token_ids and self.generator.stop_token_ids != self.renderer.text_stop_token_ids:
                raise ValueError(f"generator.stop_token_ids conflict with renderer.family={self.renderer.family!r}")
            # Message environments inherit the function fields but use a
            # different rollout driver even with a one-turn budget.
            if (
                not isinstance(self.environment, FunctionEnvConfig)
                or isinstance(self.environment, MessageEnvironmentConfig)
                or self.environment.max_turns != 1
                or self.generator.image_inputs
                or self.rollout.message_mask is not None
            ):
                raise ValueError(
                    f"{self.renderer.family} requires single-turn text FunctionEnvConfig without message masks"
                )
        if self.weights.match_inkling2_hf_export_dtypes and self.model.name != "inkling2_loop/Mini":
            raise ValueError("weights.match_inkling2_hf_export_dtypes requires inkling2_loop/Mini")
        if self.model.family == "inkling2_loop" or self.renderer.family == "inkling2_loop":
            if self.model.name != "inkling2_loop/Mini" or self.renderer.family != "inkling2_loop":
                raise ValueError("inkling2_loop/Mini requires the inkling2_loop renderer")
            if (not isinstance(self.schedule, SyncConfig) or not isinstance(self.algorithm, GRPOConfig)
                    or self.weights.backend != "nccl"):
                raise ValueError("inkling2_loop requires synchronous GRPO with NCCL")
            if self.generator.image_inputs:
                self._validate_mini_image_grpo()
            if self.inkling2_pre_w2 and self.model.ep_backend != "standard":
                raise ValueError(
                    "inkling2_pre_w2 sends router scores using AllToAllDispatchMetadata permutations and splits. "
                    "Set model.ep_backend='standard' for pre-W2."
                )
            if self.model.ep_backend == "hybridep":
                raise ValueError(
                    "Mini GRPO does not support model.ep_backend='hybridep'. "
                    "Set model.ep_backend='standard' or use 'deepep' with ordered expert replay."
                )
            if self.model.ep_backend == "deepep" and not self.algorithm.expert_replay.enabled:
                raise ValueError(
                    "Mini model.ep_backend='deepep' requires algorithm.expert_replay.enabled=True "
                    "to replay the ordered expert IDs at each layer visit. "
                    "Set model.ep_backend='standard' for a non-replay comparison."
                )
        _reject_unverified_rl_image_budget(self.renderer)
        if self.resources.trainer_tail_cache_release_free_fraction is not None and (
            not isinstance(self.schedule, SyncConfig)
            or not isinstance(self.algorithm, GRPOConfig)
            or self.model.pp != 1
        ):
            raise ValueError(
                "resources.trainer_tail_cache_release_free_fraction requires synchronous GRPO with model.pp=1"
            )
        if self.generator.image_inputs and self.model.family != "inkling2_loop" and (
            self.model.name != 'kimi_k2_7/Kimi-VL-A3B'
            or not isinstance(self.environment, MessageEnvironmentConfig)
            or self.environment.compaction is not None
            or not isinstance(self.algorithm, GRPOConfig)
            or self.algorithm.expert_replay.enabled
            or self.model.cp > 1
        ):
            raise ValueError('image_inputs requires Kimi-VL message GRPO with cp=1, no compaction and no expert replay')
        if isinstance(self.schedule, AsyncConfig):
            if self.model.pp > 1:
                raise ValueError("AsyncConfig requires model.pp=1")
            self.schedule.validate_algorithm(self.algorithm)

    def _validate_determinism(self) -> None:
        if self.flex_attention_autotune and self.model.attn_backend != "flex":
            raise ValueError("flex_attention_autotune=True requires model.attn_backend='flex'. Omit it for varlen.")
        if self.flex_attention_autotune and self.deterministic_training:
            raise ValueError("Omit flex_attention_autotune or set it to False with deterministic_training=True.")
        if self.train.deterministic_training:
            raise ValueError("Use RLConfig.deterministic_training for RL. The nested train option controls Grain only.")
        if self.deterministic_training and (
            self.train.seed is None
            or self.model.name != "inkling2_loop/Mini"
            or self.model.compile
            or not isinstance(self.schedule, SyncConfig) or not isinstance(self.algorithm, GRPOConfig)
        ):
            raise ValueError(
                "deterministic_training requires an explicit train.seed, synchronous Mini GRPO and model.compile=False"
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
            or (self.model.dp_replicate, self.model.ep) != (1, 8)
            or (self.model.tp, self.model.cp, self.model.pp) != (1, 1, 1)
            or self.resources.trainer_gpus != 8
            or (self.model.dtype, self.model.param_dtype, self.model.ac_mode, self.model.attn_backend)
            != ("bf16", "fp32", "full", "flex")
            or self.model.compile or self.model.use_mxfp8 or self.model.lora is not None
            or self.model.cpu_offload or self.model.ac_offload_block_input
            or self.model.moe_top_k is not None
            or self.model.moe_aux_loss_coeff is not None or self.model.moe_load_balance_coeff is not None
            or not self.model.freeze_expert_bias or self.model.freeze_router
            or self.train.optimizer.name != "AdamW" or self.train.vision_training is not None
            or not self.deterministic_training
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

    def _validate_inkling2_probes(self, diagnostics: RLDiagnosticsConfig) -> None:
        if diagnostics.inkling2_mtp_loss_probe and (
            self.mtp is None or self.model.name != "inkling2_loop/Mini"
        ):
            raise ValueError("train.logging.rl.inkling2_mtp_loss_probe requires Mini MTP training")
        runtime_probe = diagnostics.inkling2_muon_runtime_probe
        expert_probe = diagnostics.inkling2_muon_expert_probe
        optimizer = self.train.optimizer
        if (expert_probe or runtime_probe) and not (
            self.deterministic_training
            and self.model.name == "inkling2_loop/Mini"
            and self.mtp is not None
            and isinstance(self.algorithm, GRPOConfig)
            and self.algorithm.expert_replay.enabled
            and isinstance(optimizer, MuonAdamWConfig)
            and optimizer.muon_ns_dtype == "bf16"
            and not optimizer.muon_gather_mode
        ):
            raise ValueError(
                "inkling2_muon_expert_probe and inkling2_muon_runtime_probe require deterministic "
                "Mini GRPO with MTP and R3, and MuonAdamW with BF16 Newton-Schulz and gather mode disabled"
            )
        if expert_probe and not diagnostics.inkling2_forward_probe:
            raise ValueError("inkling2_muon_expert_probe requires inkling2_forward_probe")
        if runtime_probe and not (
            self.model.ep == self.resources.trainer_gpus == 8
            and self.model.dp_replicate == self.model.tp == self.model.pp == self.model.cp == 1
            and isinstance(optimizer, MuonAdamWConfig)
            and optimizer.muon_ns_inductor_deterministic is False
        ):
            raise ValueError(
                "inkling2_muon_runtime_probe requires DP8/EP8 and train.optimizer.muon_ns_inductor_deterministic=False"
            )
        if diagnostics.inkling2_mix_probe and not diagnostics.inkling2_router_probe:
            raise ValueError("train.logging.rl.inkling2_mix_probe requires train.logging.rl.inkling2_router_probe")
        if diagnostics.inkling2_router_probe and not diagnostics.inkling2_forward_probe:
            raise ValueError("train.logging.rl.inkling2_router_probe requires train.logging.rl.inkling2_forward_probe")
        if diagnostics.inkling2_forward_probe and not (
            self.deterministic_training and self.mtp is not None and self.algorithm.expert_replay.enabled
        ):
            raise ValueError("train.logging.rl.inkling2_forward_probe requires deterministic Mini MTP training with R3")

    def _validate_draft_publication(self) -> None:
        if (self.generator.inkling2_dspark is not None or self.generator.inkling2_single_decode_split) and (
            self.model.name != "inkling2_loop/Mini"
            or self.model.tp != 1
            or not isinstance(self.algorithm, GRPOConfig)
            or not isinstance(self.schedule, SyncConfig)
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

    def _validate_mtp(self) -> None:
        if self.mtp is None:
            return
        validate_mtp(self.model, self.train, self.mtp, rl=True)
        if (
            not isinstance(self.schedule, SyncConfig)
            or self.algorithm.name != "grpo" or self.algorithm.tis is not None
            or self.algorithm.loss_reduction != "token_mean" or self.rollout.message_mask is not None
            or self.environment.max_turns != 1 or self.packed_trim_alignment is not None
        ):
            raise ValueError(
                "mtp requires single-turn synchronous token-mean GRPO without TIS, message weighting or packed trimming"
            )
        if not self.mtp.detached:
            if self.algorithm.expert_replay.enabled or self.generator.image_inputs:
                raise ValueError("Built-in mtp requires text GRPO without expert replay")
            return
        if _has_mtp_layers(self.model):
            raise ValueError("Detached mtp cannot train an embedded head")
        if self.mtp.anchors_per_document is not None and (
            self.max_num_documents is None or document_anchor_overflow(self.mtp, self.max_num_documents)
        ):
            raise ValueError(
                "mtp.anchors_per_document requires max_num_documents and "
                "max_num_documents * anchors_per_document <= anchors_per_microbatch"
            )

    def _validate_packing(self, diagnostics: RLDiagnosticsConfig) -> None:
        if self.packed_trim_alignment is not None:
            alignment = self.packed_trim_alignment
            # QK-Clip can aggregate query maxima over padded positions. A
            # shorter input must not silently change its optimizer update.
            if isinstance(self.train.optimizer, MuonAdamWConfig) and self.train.optimizer.muon_qk_clip_tau is not None:
                raise ValueError("packed_trim_alignment cannot be combined with Muon QK-Clip")
            # Group admission freezes the actions and their behavior logprobs
            # before packing. The same all-rank suffix check applies at age one.
            kimi_groups = (
                isinstance(self.schedule, AsyncConfig)
                and self.schedule.group_mode
                and self.model.name == "kimi_k2_7/Kimi-VL-A3B"
                and self.algorithm.expert_replay.enabled
            )
            if (
                not (isinstance(self.schedule, SyncConfig) or kimi_groups)
                or self.algorithm.name != "grpo"
                or self.algorithm.tis is not None
                or self.algorithm.loss_reduction != "token_mean"
                or (self.model.tp, self.model.cp, self.model.pp) != (1, 1, 1)
                or self.model.attn_backend != "flex" or self.model.attn_mask_type != "block_causal"
                or _has_mtp_layers(self.model)
                or self.train.local_batch_size != 1
                or (
                    self.model.ep_backend != "standard"
                    and not (
                        self.model.ep_backend == "deepep"
                        and self.model.name in ("inkling2_loop/Mini", "kimi_k2_7/Kimi-VL-A3B")
                        and self.algorithm.expert_replay.enabled
                    )
                )
            ):
                raise ValueError(
                    "packed_trim_alignment requires sync or Kimi-VL async group mode with ordered replay, "
                    "token-mean GRPO without TIS or MTP, "
                    "block-causal FlexAttention, standard EP or Mini/Kimi-VL DeepEP with ordered replay, "
                    "TP=CP=PP=1 and train.local_batch_size=1"
                )
            if self.train.seq_len % alignment or alignment % self.algorithm.num_loss_chunks:
                raise ValueError(
                    "packed_trim_alignment must divide train.seq_len and be a multiple of algorithm.num_loss_chunks"
                )
        if diagnostics.packed_extent_shadow and (
            not isinstance(self.algorithm, GRPOConfig) or self.algorithm.tis is not None
            or (self.model.tp, self.model.cp, self.model.pp) != (1, 1, 1)
        ):
            # A TIS pass rebinds masks in the local column while another thread
            # would still be reading the full, pre-correction host grid.
            raise ValueError("train.logging.rl.packed_extent_shadow requires GRPO without TIS and TP=CP=PP=1")

    def _validate_importance_sampling(self) -> None:
        if self.algorithm.tis is not None:
            if isinstance(self.algorithm, PPOConfig) and self.algorithm.advantage_estimator == "gae":
                raise ValueError("algorithm.tis conflicts with algorithm.advantage_estimator='gae'")
            if _has_mtp_layers(self.model):
                raise ValueError("algorithm.tis requires model.num_mtp_layers=0 and empty model.mtp_layers")
            for axis in ("pp", "cp", "tp"):
                if getattr(self.model, axis) > 1:
                    raise ValueError(f"algorithm.tis requires model.{axis}=1")
            async_correct = isinstance(self.schedule, AsyncConfig) and self.schedule.stale_policy == "correct"
            if not async_correct and getattr(self.schedule, "max_policy_age", 0) > 1:
                raise ValueError(
                    "algorithm.tis requires schedule.max_policy_age <= 1 unless "
                    "schedule is AsyncConfig(stale_policy='correct')"
                )
            if getattr(self.generator, "structured_outputs", None):
                raise ValueError("algorithm.tis conflicts with generator.structured_outputs during training")

    def _validate_stream_training(self, diagnostics: RLDiagnosticsConfig) -> None:
        schedule = self.schedule
        group_mode = isinstance(schedule, AsyncConfig) and schedule.group_mode
        if self.stream_training is None and not group_mode:
            return
        if self.resources.is_colocated or not (isinstance(schedule, SyncConfig) or group_mode):
            raise ValueError("stream_training requires disjoint GPUs and SyncConfig or AsyncConfig(group_mode=True)")
        algorithm = self.algorithm
        message_multi_turn = (
            isinstance(self.environment, MessageEnvironmentConfig)
            and self.environment.max_turns > 1
            and self.environment.compaction is None
        )
        if (
            not isinstance(algorithm, GRPOConfig)
            or algorithm.tis is not None
            or algorithm.loss_reduction != "token_mean"
            or algorithm.max_candidate_groups is not None
            or self.generator.image_inputs
            or self.mtp is not None
            or self.rollout.message_mask is not None
            or not isinstance(self.environment, FunctionEnvConfig)
            or (self.environment.max_turns != 1 and not message_multi_turn)
            or (self.model.tp, self.model.pp, self.model.cp) != (1, 1, 1)
        ):
            raise ValueError(
                "stream_training and group_mode require text FunctionEnvConfig or non-compacting "
                "multi-turn MessageEnvironmentConfig, token-mean GRPO, "
                "TP=PP=CP=1 and no TIS, MTP, message masks or candidate refill"
            )
        if self.stream_training is not None and self.stream_training.ready_window is not None:
            if self.stream_training.dispatch not in ("early", "adaptive") or not isinstance(schedule, SyncConfig):
                raise ValueError("ready_window requires synchronous early dispatch or synchronous adaptive dispatch")
            if self.stream_training.ready_window > algorithm.num_prompts_per_step:
                raise ValueError("ready_window cannot exceed num_prompts_per_step")
        if self.stream_training is not None and self.stream_training.groups_per_batch > algorithm.num_prompts_per_step:
            raise ValueError("stream_training.groups_per_batch must not exceed algorithm.num_prompts_per_step")
        if self.stream_training is not None and (
            diagnostics.parity.mode != "off" or diagnostics.logprob_ulp or diagnostics.block_metrics
        ):
            raise ValueError(
                "stream_training requires train.logging.rl.parity.mode='off', logprob_ulp=False and block_metrics=False"
            )
        if isinstance(schedule, AsyncConfig):
            if schedule.checkpoint_prefetch_groups and not self.train.logging.save_weights:
                raise ValueError("checkpoint_prefetch_groups requires train.logging.save_weights")
            if schedule.max_policy_age and algorithm.off_policy_correction != "ppo_clip":
                raise ValueError("group_mode with age one requires algorithm.off_policy_correction='ppo_clip'")
            if self.environment.dataset_mode != "stream" or self.evaluation is not None:
                raise ValueError("group_mode requires dataset_mode='stream' and no periodic evaluation")

    def _validate_pipelined_schedule(self) -> None:
        if isinstance(self.schedule, PipelinedConfig):
            # The age/overlap pairing itself (age 0 <-> dcp_save, age 1 <->
            # train) is pinned by PipelinedConfig's own model validator, so
            # an inconsistent schedule never reaches this point.
            if self.schedule.max_policy_age == 1 and self.algorithm.off_policy_correction != "ppo_clip":
                raise ValueError(
                    "schedule.max_policy_age=1 trains one-version-old batches "
                    "and requires algorithm.off_policy_correction='ppo_clip' "
                    "so the off-policy correction is an explicit recipe "
                    "declaration of the existing PPO ratio/clip; got "
                    f"{self.algorithm.off_policy_correction!r}"
                )
            if self.schedule.max_policy_age == 1 and self.evaluation is not None:
                raise ValueError(
                    "evaluation is unsupported for age-1 pipelined schedules: "
                    "lookahead cannot pause for frozen-policy evaluation"
                )

    def _validate_critic(self) -> None:
        if isinstance(self.algorithm, PPOConfig) and self.algorithm.critic is not None:
            if self.train.optimizer.name == "MuonAdamW" and self.algorithm.critic.lr_multiplier is not None:
                raise ValueError(
                    "train.optimizer.name='MuonAdamW' cannot create a separate value-head optimizer group. "
                    "Set algorithm.critic.lr_multiplier=None or use train.optimizer.name='AdamW'."
                )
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

    def _validate_batch_geometry(self) -> None:
        from titaninfra.config._execution import requested_rollout_slots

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
        expected_batch = requested_rollout_slots(self)
        self._validate_rollout_budget()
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
        resolve_generator_slots(self.resources, self.generator, replicas=replicas)
        if self.rollout_test is not None and self.rollout_test.sample_count % self.algorithm.num_prompts_per_step != 0:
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
        if self.train.global_batch_size == -1 or "global_batch_size" not in self.train.model_fields_set:
            # _bind_rollout_input isolates this copy. Keep the derived value out
            # of explicit inputs so editing the algorithm can change the draw.
            object.__setattr__(self.train, "global_batch_size", expected_batch)
            self.train.model_fields_set.discard("global_batch_size")
        elif self.train.global_batch_size != expected_batch:
            raise ValueError(
                "train.global_batch_size must equal "
                "algorithm.group_size * algorithm.num_prompts_per_step "
                f"({self.algorithm.group_size} * {self.algorithm.num_prompts_per_step} = {expected_batch}), "
                f"got {self.train.global_batch_size}. For automatic sizing, omit train.global_batch_size or use -1."
            )
        self._validate_rollout_concurrency(shared_pool)
        self._validate_publication_ports(replicas)

    def _validate_rollout_budget(self) -> None:
        rollout_budget = self.rollout.max_prompt_tokens + self.rollout.max_response_tokens
        if rollout_budget > self.train.seq_len:
            raise ValueError(
                "rollout.max_prompt_tokens + rollout.max_response_tokens must "
                f"fit train.seq_len ({rollout_budget} > {self.train.seq_len})"
            )
        if self.environment.timeout_seconds is not None and self.generator.request_timeout_seconds is not None:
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

    def _validate_rollout_concurrency(self, shared_pool: bool) -> None:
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

    def _validate_publication_ports(self, replicas: int) -> None:
        last_nccl_port = self.weights.nccl_base_port + self.resources.generator_gpus - 1
        if last_nccl_port > 65535:
            raise ValueError(
                "weights.nccl_base_port plus generator_gpus exceeds the valid port range: "
                f"last replica port would be {last_nccl_port}"
            )
        http_port = urlsplit(self.generator.base_url).port
        if http_port is not None:
            last_http_port = http_port + self.resources.generator_gpus - 1
            if last_http_port > 65535:
                raise ValueError(
                    f"generator.base_url port {http_port} with resources.generator_gpus={replicas} "
                    f"requires replica port {last_http_port}, which exceeds 65535"
                )
            if max(http_port, self.weights.nccl_base_port) <= min(last_http_port, last_nccl_port):
                raise ValueError(
                    "generator HTTP and NCCL replica port ranges overlap: "
                    f"HTTP={http_port}..{last_http_port}, "
                    f"NCCL={self.weights.nccl_base_port}..{last_nccl_port}"
                )

    def _validate_evaluation_and_recovery(self) -> None:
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

    def _validate_objective(self) -> None:
        if self.algorithm.kl_coef != 0:
            raise ValueError(
                f"P2 production GRPOLoss has no KL term and requires algorithm.kl_coef=0; got {self.algorithm.kl_coef}"
            )
        if isinstance(self.algorithm, (DrGRPOConfig, GSPOConfig, CISPOConfig, IcePopConfig, DPPOConfig)):
            if not isinstance(self.schedule, SyncConfig):
                raise ValueError(f"{self.algorithm.name} requires a synchronous schedule")
            if isinstance(self.algorithm, GSPOConfig):
                if self.model.pp != 1 or self.model.tp != 1 or self.model.cp != 1:
                    raise ValueError("GSPO requires pp=tp=cp=1 for complete packed responses")
                if _has_mtp_layers(self.model):
                    raise ValueError("GSPO does not support MTP")
        elif self.algorithm.loss_reduction != "token_mean":
            raise ValueError(f"P2 only supports loss_reduction='token_mean'; got {self.algorithm.loss_reduction!r}")

    def _validate_sampling_support(self) -> None:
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
        self._validate_expert_replay()
        # Masking truncates behavior support and renormalizes probabilities.
        # TIS, PPO clipping and R3 cannot restore absolute continuity; the trainer
        # must replay the grammar mask and its logsumexp normalization.
        if self.generator.structured_outputs is not None:
            raise ValueError(
                "generator.structured_outputs is evaluation/client-only until trainer grammar-mask "
                "replay and support receipts are implemented; it cannot be used for RL training"
            )

    def _validate_expert_replay(self) -> None:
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
            if not self.generator.enable_prefix_caching:
                raise ValueError(
                    "algorithm.expert_replay.enabled requires "
                    "generator.enable_prefix_caching=True: vLLM refuses to start "
                    "with --enable-return-routed-experts with prefix caching disabled"
                )

    def _resolve_generator_sampling(self) -> None:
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

    def _validate_initial_policy(self) -> None:
        if self.generator.policy_version != 0 or self.generator.expected_weight_version != "default":
            raise ValueError(
                "initial run must start at policy_version=0 with "
                "expected_weight_version='default'; got policy_version="
                f"{self.generator.policy_version}, expected_weight_version="
                f"{self.generator.expected_weight_version!r}"
            )

    def _validate_environment(self) -> None:
        if not self.environment.dataset:
            raise ValueError("environment.dataset must be a nonempty trusted import path")
        validate_task_pair(self)
        if not uses_bound_checkpoint(self):
            for option, default in (("checkpoint_hash_workers", 4), ("checkpoint_prefetch_depth", 0)):
                if getattr(self.resources, option) != default:
                    raise ValueError(
                        f"resources.{option} requires a bound task pair, independent MTP or DistMuon checkpoint"
                    )
        environment_factory = getattr(self.environment, "factory", None)
        self._validate_rl_gym(environment_factory)
        self._validate_if_gym(environment_factory)
        self._validate_environment_rollout()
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

    def _validate_rl_gym(self, environment_factory: str | None) -> None:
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

    def _validate_if_gym(self, environment_factory: str | None) -> None:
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

    def _validate_environment_rollout(self) -> None:
        if isinstance(self.environment, MessageEnvironmentConfig):
            if self.environment.partial_rollout.mixed_version_policy == "latest_only":
                if self.algorithm.off_policy_correction is None and self.algorithm.tis is None:
                    raise ValueError("latest_only requires algorithm.off_policy_correction or algorithm.tis")
                if self.algorithm.expert_replay.enabled:
                    raise ValueError("latest_only cannot stitch mixed-version R3 captures")
                if isinstance(self.algorithm, PPOConfig) and self.algorithm.advantage_estimator == "gae":
                    raise ValueError("latest_only does not support token-level GAE")
            if self.environment.turn_ledger is not None and self.algorithm.expert_replay.enabled:
                raise ValueError("turn_ledger cannot store routed experts. Disable expert_replay or omit turn_ledger.")
            # R3 stitches captures within each continuous segment. A policy
            # rewrite must carry a proof before starting another segment.
            if self.environment.compaction is not None:
                if self.algorithm.expert_replay.enabled:
                    raise ValueError("R3 with compaction requires verified independent segment route replay")
                if not isinstance(self.algorithm, GRPOConfig) or not isinstance(self.schedule, SyncConfig):
                    raise ValueError("compaction requires synchronous GRPO")
                if self.algorithm.tis or self.mtp is not None or _has_mtp_layers(self.model):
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
                    f"P2 single-turn environment requires environment.max_turns=1; got {self.environment.max_turns}"
                )
