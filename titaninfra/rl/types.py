"""Canonical RL domain records.

These frozen records are the single source of truth crossing environment,
backend and algorithm boundaries. Completion always retains the original
sampled ``token_ids`` and ``behavior_logprobs``; downstream training must not
parse and re-render them into new training tokens.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from titaninfra.config import PartialRolloutConfig
from titaninfra.rl.agent.compaction import CompactionEvent
from titaninfra.rl.agent.trajectory import HistoryRewriteProof, Segment, segments
from titaninfra.rl.agent.tree import TrajectoryTree
from titaninfra.rl.expert_replay import RoutedExpertsArtifact
from titaninfra.rl.spec_decode import SpecDecodeMetrics
from titaninfra.rl.vision import RenderedImage

__all__ = [
    "Sample",
    "Completion",
    "Turn",
    "Rollout",
    "TreeRollout",
    "RolloutGroup",
    "RubricOutput",
    "SessionScore",
    "WeightVerification",
    "PoolWeightVerification",
    "RolloutStatus",
    "TokenProvenance",
    "BridgeAction",
]


class BridgeAction(str, Enum):
    """How a newly rendered prompt relates to the preceding sampled turn."""

    EXTEND = "extend"
    FULL_RENDER = "full_render"
    REJECT = "reject"


class TokenProvenance(str, Enum):
    """Where a completion's ``token_ids`` came from.

    ``BEHAVIOR`` tokens are the original tokens sampled by the behavior
    policy (together with their behavior logprobs); ``RENDERED`` tokens were
    re-rendered from text and carry no behavior logprobs of their own.
    """

    BEHAVIOR = "behavior"
    RENDERED = "rendered"


class RolloutStatus(str, Enum):
    """Terminal status of a rollout.

    Infra failures (``ERROR_INFRA``) are infrastructure problems, not model
    behavior: they are excluded from training and never become reward.
    Unknown or unsupported states fail closed (not trainable).
    """

    COMPLETED = "completed"
    ERROR_PARSE = "error_parse"
    ERROR_POLICY = "error_policy"
    REPETITION = "repetition"
    ERROR_TIMEOUT = "error_timeout"
    ERROR_INFRA = "error_infra"
    ERROR_UNKNOWN = "error_unknown"
    TRUNCATED_MAX_LENGTH = "truncated_max_length"
    TRUNCATED_MAX_TURNS = "truncated_max_turns"
    TRUNCATED_PROMPT_TOO_LONG = "truncated_prompt_too_long"
    FIRST_PROMPT_TOO_LONG = "first_prompt_too_long"

    @property
    def is_truncated(self) -> bool:
        """Explicit budget cutoffs. A rejected first prompt never started."""
        return self in (self.TRUNCATED_MAX_LENGTH, self.TRUNCATED_MAX_TURNS, self.TRUNCATED_PROMPT_TOO_LONG)

    @property
    def is_trainable(self) -> bool:
        """Whether this status permits scoring and admission checks.

        The controller separately excludes whole truncated trajectories.
        Infra failures, unknown errors and prompt budget rejections
        never qualify, regardless of the completion.
        """
        return self in _TRAINABLE_STATUSES


_TRAINABLE_STATUSES = frozenset(
    {
        RolloutStatus.COMPLETED,
        RolloutStatus.ERROR_PARSE,
        RolloutStatus.ERROR_POLICY,
        RolloutStatus.REPETITION,
        RolloutStatus.ERROR_TIMEOUT,
        RolloutStatus.TRUNCATED_MAX_LENGTH,
        RolloutStatus.TRUNCATED_MAX_TURNS,
    }
)


def _require_nonempty_id(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a nonempty string, got {value!r}")
    return value


def _require_nonnegative_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{field_name} must be nonnegative, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class Sample:
    """A training prompt: a stable id, chat messages and task metadata."""

    sample_id: str
    messages: tuple[Mapping[str, Any], ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_id(self.sample_id, "sample_id")
        messages = tuple(self.messages)
        if not messages:
            raise ValueError("messages must contain at least one message")
        object.__setattr__(self, "messages", messages)


@dataclass(frozen=True, slots=True)
class Completion:
    """One assistant completion produced by the behavior policy.

    ``token_ids`` and ``behavior_logprobs`` are the original sampled values
    and must have exactly the same length; both are always retained.
    """

    token_ids: tuple[int, ...]
    behavior_logprobs: tuple[float, ...]
    finish_reason: str
    policy_version: int
    message: Mapping[str, Any]
    request_id: str
    rollout_id: str | None = None
    provenance: TokenProvenance | str | None = None
    tokenizer_version: str | None = None
    wall_time_ms: float | None = None
    behavior_request_ids: tuple[str, ...] | None = None
    num_turns: int | None = None
    num_behavior_calls: int | None = None
    stop_reason: int | str | None = None
    """The engine-reported stop reason for this very completion.

    vLLM reports the fired stop token id (int), a stop string (str), or None
    (e.g. a ``length`` finish). Per-request evidence carried on the frozen
    record itself — safe under concurrent rollouts, unlike any client-side
    "last response" snapshot. The value is produced by the generate backend
    (e.g. ``VLLMGenerateClient``) and validated strictly here.
    """
    routed_experts: RoutedExpertsArtifact | None = None
    """Captured MoE routing rows (R3), immutable; ``None`` unless expert
    replay is enabled and the server returned a valid artifact. Trailing and
    default-``None`` so existing construction sites stay source-compatible."""

    weight_version_spans: tuple[tuple[int, int, int], ...] = ()
    cache_salt: str | None = None
    cached_tokens: int | None = None
    sampling_seed: int | None = None
    """Seed sent in this request's sampling parameters, if supplied by the client."""

    spec_decode_metrics: SpecDecodeMetrics | None = None
    """Optional speculative counters for this request. Missing counts are unknown."""

    def __post_init__(self) -> None:
        metrics = self.spec_decode_metrics
        if isinstance(metrics, Mapping):
            # The turn ledger decodes nested records into mappings.
            object.__setattr__(self, "spec_decode_metrics", SpecDecodeMetrics.from_payload(metrics))
        elif metrics is not None and not isinstance(metrics, SpecDecodeMetrics):
            raise ValueError("spec_decode_metrics must be a SpecDecodeMetrics record")
        token_ids = tuple(self.token_ids)
        spans = tuple(tuple(span) for span in self.weight_version_spans)
        cursor = 0
        for start, end, version in spans:
            if (
                any(type(x) is not int for x in (start, end, version))
                or start != cursor
                or end <= start
                or version != self.policy_version
            ):
                raise ValueError("invalid weight_version_spans coverage or version")
            cursor = end
        if spans and cursor != len(token_ids):
            raise ValueError("weight_version_spans must cover all sampled tokens")
        object.__setattr__(self, "weight_version_spans", spans)
        if self.cached_tokens is not None:
            _require_nonnegative_int(self.cached_tokens, "cached_tokens")
        if self.sampling_seed is not None:
            _require_nonnegative_int(self.sampling_seed, "sampling_seed")
        behavior_logprobs = tuple(self.behavior_logprobs)
        object.__setattr__(self, "token_ids", token_ids)
        object.__setattr__(self, "behavior_logprobs", behavior_logprobs)

        if not token_ids:
            raise ValueError("token_ids must be nonempty")
        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise ValueError(f"token_ids must contain integers, got {token_id!r}")
        if len(behavior_logprobs) != len(token_ids):
            raise ValueError(
                "behavior_logprobs must have exactly one entry per token_id "
                f"({len(behavior_logprobs)} logprobs for {len(token_ids)} tokens)"
            )
        for logprob in behavior_logprobs:
            if isinstance(logprob, bool) or not isinstance(logprob, (int, float)) or not math.isfinite(logprob):
                raise ValueError(f"behavior_logprobs must be finite, got {logprob!r}")

        if not isinstance(self.message, Mapping):
            raise ValueError(f"message must be a mapping, got {type(self.message).__name__}")
        if self.message.get("role") != "assistant":
            raise ValueError(f"message role must be 'assistant', got {self.message.get('role')!r}")
        if not isinstance(self.message.get("content"), str):
            raise ValueError("message content must be a string; empty stop-only turns are valid")

        if not isinstance(self.finish_reason, str) or not self.finish_reason:
            raise ValueError(f"finish_reason must be a nonempty string, got {self.finish_reason!r}")
        _require_nonnegative_int(self.policy_version, "policy_version")
        _require_nonempty_id(self.request_id, "request_id")
        if self.rollout_id is not None:
            _require_nonempty_id(self.rollout_id, "rollout_id")
        if self.tokenizer_version is not None:
            _require_nonempty_id(self.tokenizer_version, "tokenizer_version")

        provenance = self.provenance
        if provenance is None:
            provenance = TokenProvenance.BEHAVIOR
        if isinstance(provenance, str):
            try:
                provenance = TokenProvenance(provenance)
            except ValueError:
                valid = ", ".join(sorted(member.value for member in TokenProvenance))
                raise ValueError(f"provenance must be one of: {valid}; got {self.provenance!r}") from None
        object.__setattr__(self, "provenance", provenance)

        if self.behavior_request_ids is not None:
            object.__setattr__(self, "behavior_request_ids", tuple(self.behavior_request_ids))

        stop_reason = self.stop_reason
        if stop_reason is not None:
            if isinstance(stop_reason, bool) or not isinstance(stop_reason, (int, str)):
                raise ValueError(
                    f"stop_reason must be an int, a string or None, got {stop_reason!r}"
                )
            if isinstance(stop_reason, int):
                if stop_reason < 0:
                    raise ValueError(
                        f"stop_reason token id must be non-negative, got {stop_reason!r}"
                    )
            elif not stop_reason:
                raise ValueError("stop_reason string must be non-empty, got ''")

        if self.routed_experts is not None and not isinstance(
            self.routed_experts, RoutedExpertsArtifact
        ):
            raise ValueError(
                "routed_experts must be a RoutedExpertsArtifact or None, got "
                f"{type(self.routed_experts).__name__}"
            )


@dataclass(frozen=True, slots=True)
class Turn:
    """One turn of a rollout, holding the original completion unchanged.

    ``prompt_token_ids`` are the renderer's actual prompt input ids, passed
    through verbatim by the rollout service; they are never re-tokenized from
    message text. The default empty tuple keeps the pre-prompt domain path
    working; the training-sample bridge rejects a turn whose prompt is empty.
    ``prompt_prefix_len`` and ``bridge_action`` record the verified relationship
    with the preceding sampled history; both default to ``None`` for legacy
    single-turn records.
    """

    completion: Completion
    prompt_token_ids: tuple[int, ...] = ()
    prompt_prefix_len: int | None = None
    bridge_action: BridgeAction | str | None = None
    compaction_event: CompactionEvent | None = None
    history_rewrite: HistoryRewriteProof | None = None
    images: tuple[RenderedImage, ...] = ()
    message_mask_json: str | None = None
    token_scales: tuple[float, ...] = ()
    block_spans: tuple[tuple[int, int, str], ...] = ()
    query_start: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.completion, Completion):
            raise ValueError(f"completion must be a Completion, got {type(self.completion).__name__}")
        object.__setattr__(self, "token_scales", tuple(self.token_scales))
        object.__setattr__(self, "block_spans", tuple(tuple(span) for span in self.block_spans))
        if self.token_scales and (len(self.token_scales) != len(self.completion.token_ids)
                                  or any(not math.isfinite(w) or w < 0 for w in self.token_scales)):
            raise ValueError("token_scales must align with sampled ids and be finite and nonnegative")
        if self.query_start is not None:
            _require_nonnegative_int(self.query_start, "query_start")
        prompt_token_ids = tuple(self.prompt_token_ids)
        for token_id in prompt_token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise ValueError(f"prompt_token_ids must contain integers, got {token_id!r}")
        object.__setattr__(self, "prompt_token_ids", prompt_token_ids)
        if self.prompt_prefix_len is not None:
            _require_nonnegative_int(self.prompt_prefix_len, "prompt_prefix_len")
            if self.prompt_prefix_len > len(prompt_token_ids):
                raise ValueError(
                    "prompt_prefix_len must not exceed the full prompt length "
                    f"({self.prompt_prefix_len} > {len(prompt_token_ids)})"
                )
        action = self.bridge_action
        if isinstance(action, str):
            try:
                action = BridgeAction(action)
            except ValueError:
                valid = ", ".join(sorted(member.value for member in BridgeAction))
                raise ValueError(
                    f"bridge_action must be one of: {valid}; got {self.bridge_action!r}"
                ) from None
        if action is not None and not isinstance(action, BridgeAction):
            raise ValueError(
                f"bridge_action must be a BridgeAction, string or None, got {type(action).__name__}"
            )
        object.__setattr__(self, "bridge_action", action)
        if self.history_rewrite is not None and not isinstance(self.history_rewrite, HistoryRewriteProof):
            raise ValueError(
                "history_rewrite must be a HistoryRewriteProof or None, got "
                f"{type(self.history_rewrite).__name__}"
            )
        if self.history_rewrite is not None and self.compaction_event is not None:
            raise ValueError("history rewrite proof and compaction event are mutually exclusive")
        object.__setattr__(self, "images", tuple(self.images))


@dataclass(frozen=True, slots=True)
class RubricOutput:
    """Reward produced by a rubric, with optional task-success evidence."""

    reward: float
    breakdown: Mapping[str, Any] | None = None
    success: bool | None = None

    def __post_init__(self) -> None:
        reward = float(self.reward)
        if not math.isfinite(reward):
            raise ValueError(f"reward must be finite, got {self.reward!r}")
        object.__setattr__(self, "reward", reward)
        if self.success is not None and not isinstance(self.success, bool):
            raise ValueError(f"success must be bool or None, got {self.success!r}")


@dataclass(frozen=True, slots=True)
class WeightVerification:
    """Server-side checksum movement observed across one committed version.

    ``generator_index`` identifies the pool replica this evidence came from
    (``generator-<i>`` in :class:`PoolWeightVerification` aggregates); a lone
    generator's verification leaves it ``None``.
    """

    policy_version: int
    previous_policy_version: int
    weight_version: str
    checksum_count: int
    changed: int
    unchanged: int
    changed_keys: tuple[str, ...]
    added: tuple[str, ...]
    removed: tuple[str, ...]
    generator_index: int | None = None
    verification_mode: str = "full"
    total_tensor_count: int = 0
    last_full_verified_version: int = 0
    sampled_digests: tuple[tuple[str, str], ...] = ()
    get_version_rpc_seconds: float = 0.0
    checksum_rpc_seconds: float = 0.0
    resume_rpc_seconds: float = 0.0
    inventory_sha256: str | None = None
    """Canonical digest of a full server checksum map, absent for sampled reads."""

    def verification_metrics(self) -> dict:
        return {
            "weights/verification_mode": self.verification_mode,
            "weights/verified_tensor_count": self.checksum_count,
            "weights/total_tensor_count": self.total_tensor_count,
            "weights/last_full_verified_version": self.last_full_verified_version,
            "weights/get_version_rpc_seconds": self.get_version_rpc_seconds,
            "weights/checksum_rpc_seconds": self.checksum_rpc_seconds,
            "weights/resume_rpc_seconds": self.resume_rpc_seconds,
        }


@dataclass(frozen=True, slots=True)
class PoolWeightVerification(WeightVerification):
    """Weight verification aggregated across every replica of a generator pool.

    The scalar counts sum the per-replica evidence and the key tuples are
    namespaced with a ``generator-<i>:`` prefix, so a drifted replica is
    identifiable from the aggregate keys alone. ``replicas`` carries each
    replica's original :class:`WeightVerification` restamped with its
    ``generator_index``, preserving the full per-replica evidence.
    """

    replicas: tuple[WeightVerification, ...] = ()

    def __post_init__(self) -> None:
        replicas = tuple(self.replicas)
        for replica in replicas:
            if not isinstance(replica, WeightVerification):
                raise ValueError(
                    f"replicas must contain WeightVerification records, got "
                    f"{type(replica).__name__}"
                )
        object.__setattr__(self, "replicas", replicas)


@dataclass(frozen=True, slots=True)
class SessionScore:
    """Private verifier receipt for one sibling at one terminal boundary."""

    session_id: str
    sample_id: str
    policy_version: int
    turn_count: int
    score: float
    state_digest: str
    # Simulation steps actually executed can differ from model decisions.
    physical_steps: int | None = field(default=None, kw_only=True)
    initial_state_digest: str | None = field(default=None, kw_only=True)
    # Optional binding to the last tool PNG in the final prompt.
    observation_sha256: str | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True)
class Rollout:
    """The full record of one sampled trajectory for one sample."""

    sample_id: str
    policy_version: int
    status: RolloutStatus
    turns: tuple[Turn, ...]
    reward: RubricOutput | None = None
    environment_score: SessionScore | None = field(default=None, kw_only=True)
    block_observed: bool = field(default=False, kw_only=True)
    tool_events: tuple[str, ...] | None = field(default=None, kw_only=True)
    # Safe worker diagnostic for ERROR_INFRA. It carries no raw exception, request, or response text.
    infra_error: str | None = field(default=None, kw_only=True)
    inkling2_thinking_counts: tuple[tuple[str, int], ...] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    """In-memory protocol counts from the opt-in block diagnostic."""

    @property
    def segments(self) -> tuple[Segment, ...]:
        return segments(self.turns)

    @property
    def is_truncated(self) -> bool:
        """Exclude all turns from statistics if any turn hit its length limit."""
        return self.status.is_truncated or self.has_length_finish

    @property
    def has_length_finish(self) -> bool:
        """A partial turn excludes its entire trajectory from ranking and supervision."""
        return any(turn.completion.finish_reason == "length" for turn in self.turns)

    def __post_init__(self) -> None:
        _require_nonempty_id(self.sample_id, "sample_id")
        _require_nonnegative_int(self.policy_version, "policy_version")
        status = self.status
        if isinstance(status, str):
            status = RolloutStatus(status)
        if not isinstance(status, RolloutStatus):
            raise ValueError(f"status must be a RolloutStatus, got {type(self.status).__name__}")
        object.__setattr__(self, "status", status)
        turns = tuple(self.turns)
        for turn in turns:
            if not isinstance(turn, Turn):
                raise ValueError(f"turns must contain Turn records, got {type(turn).__name__}")
        object.__setattr__(self, "turns", turns)
        if self.reward is not None and not isinstance(self.reward, RubricOutput):
            raise ValueError(f"reward must be a RubricOutput or None, got {type(self.reward).__name__}")


@dataclass(frozen=True, slots=True, kw_only=True)
class TreeRollout(Rollout):
    """One scored episode; flattened turns enumerate ownership, never a causal stream."""

    tree: TrajectoryTree
    partial_rollout: PartialRolloutConfig = PartialRolloutConfig()

    @classmethod
    def from_tree(cls, sample_id, policy_version, status, tree, reward=None, *, partial_rollout=None):
        turns = tuple(t for b in tree.branches for t in b.turns)
        return cls(sample_id, policy_version, status, turns, reward, tree=tree,
                   partial_rollout=partial_rollout or PartialRolloutConfig())

    def __post_init__(self):
        Rollout.__post_init__(self)
        if self.turns != tuple(t for b in self.tree.branches for t in b.turns):
            raise ValueError('turn ownership differs from tree')

    @property
    def segments(self):
        return tuple(s for b in self.tree.branches for s in b.segments)


@dataclass(frozen=True, slots=True)
class RolloutGroup:
    """The group of rollouts sharing one prompt, used for GRPO advantages.

    ``advantages`` optionally carries the algorithm-dispatched per-rollout
    advantages in original sibling order. A ``None`` entry denotes a length
    exclusion, distinct from an eligible sibling with zero advantage.
    ``candidate_indices`` preserves original slots for estimation and packing.
    It excludes unfinished budget cutoffs and non-scoreable outcomes while
    keeping completed task failures available for group-relative learning.
    """

    group_id: str
    sample_id: str
    rollouts: tuple[Rollout, ...]
    advantages: tuple[float | None, ...] | None = None
    candidate_indices: tuple[int, ...] = field(init=False, repr=False)
    environment_intervals: tuple[tuple[float, float], ...] = field(default=(), compare=False, repr=False)

    def __post_init__(self) -> None:
        _require_nonempty_id(self.group_id, "group_id")
        _require_nonempty_id(self.sample_id, "sample_id")
        rollouts = tuple(self.rollouts)
        if not rollouts:
            raise ValueError("rollouts must be nonempty")
        for rollout in rollouts:
            if not isinstance(rollout, Rollout):
                raise ValueError(f"rollouts must contain Rollout records, got {type(rollout).__name__}")
        object.__setattr__(self, "rollouts", rollouts)
        candidates = tuple(
            index
            for index, rollout in enumerate(rollouts)
            if (
                rollout.status.is_trainable
                and bool(rollout.turns)
                and not rollout.is_truncated
                and rollout.status is not RolloutStatus.REPETITION
            )
        )
        object.__setattr__(self, "candidate_indices", candidates)
        if self.advantages is not None:
            advantages = tuple(self.advantages)
            if len(advantages) != len(rollouts):
                raise ValueError(
                    "advantages must have exactly one entry per rollout "
                    f"({len(advantages)} advantages for {len(rollouts)} rollouts)"
                )
            eligible = set(candidates)
            for index, advantage in enumerate(advantages):
                if index not in eligible:
                    if advantage is not None:
                        raise ValueError("advantages must be None for length-excluded trajectories")
                    continue
                if (
                    isinstance(advantage, bool)
                    or not isinstance(advantage, (int, float))
                    or not math.isfinite(advantage)
                ):
                    raise ValueError(
                        f"advantages must be finite real numbers, got {advantage!r}"
                    )
            object.__setattr__(self, "advantages", advantages)
