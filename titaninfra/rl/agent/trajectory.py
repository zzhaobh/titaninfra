from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import msgspec

from titaninfra.config import PartialRolloutConfig
from titaninfra.config._history import parse_history_policy
from titaninfra.data.schema import HistoryPolicy

if TYPE_CHECKING:
    from titaninfra.rl.types import Turn


@dataclass(frozen=True, slots=True)
class Segment:
    """Half-open document coordinates; policy spans cover assistant targets only."""

    segment_id: str
    parent_segment_id: str | None
    turn_start: int
    turn_end: int
    prompt_spans: tuple[tuple[int, int], ...]
    completion_spans: tuple[tuple[int, int], ...]
    policy_spans: tuple[tuple[int, int, int], ...]

    def __post_init__(self):
        if (
            not self.segment_id
            or self.parent_segment_id == self.segment_id
            or self.turn_start < 0
            or self.turn_end <= self.turn_start
        ):
            raise ValueError("invalid segment identity or turn range")
        if len(self.prompt_spans) != self.turn_end - self.turn_start:
            raise ValueError("missing prompt spans")
        cursor = 0
        spans = iter(self.policy_spans)
        for (a, b), (c, d) in zip(self.prompt_spans, self.completion_spans, strict=True):
            if a != cursor or b != c or b < a or d <= c:
                raise ValueError("invalid document spans")
            while c < d:
                x, y, v = next(spans, (-1, -1, -1))
                if x != c or not x < y <= d or v < 0:
                    raise ValueError("invalid policy span")
                c = y
            cursor = d
        if next(spans, None) is not None:
            raise ValueError("surplus policy span")


@dataclass(frozen=True, slots=True)
class HistoryRewriteProof:
    """Exact renderer evidence for a deliberate HistoryPolicy prompt rewrite.

    ``changed_span`` is canonical and contains the smallest replacement in
    both token sequences after retaining their common prefix and suffix.
    This proof is separate from ``CompactionEvent`` because history-policy
    rewrites have a different cause and acceptance path.
    """

    before_tokens: tuple[int, ...]
    after_tokens: tuple[int, ...]
    changed_span: tuple[tuple[int, int], tuple[int, int]]
    policy_json: bytes
    reason: str = "history_policy"

    def __post_init__(self) -> None:
        before = tuple(self.before_tokens)
        after = tuple(self.after_tokens)
        object.__setattr__(self, "before_tokens", before)
        object.__setattr__(self, "after_tokens", after)
        if any(type(token) is not int or token < 0 for token in (*before, *after)):
            raise ValueError("history rewrite proof tokens must be nonnegative integers")
        if self.reason != "history_policy":
            raise ValueError("history rewrite proof reason must be 'history_policy'")
        try:
            policy_json = bytes(self.policy_json)
            snapshot = msgspec.json.decode(policy_json)
            if parse_history_policy(snapshot) is None:
                raise ValueError("history policy snapshot cannot be null")
        except (TypeError, ValueError, msgspec.DecodeError) as exc:
            raise ValueError("history rewrite proof requires a valid HistoryPolicy snapshot") from exc
        object.__setattr__(self, "policy_json", policy_json)
        spans = self.changed_span
        if not isinstance(spans, (tuple, list)) or len(spans) != 2 or any(
            not isinstance(span, (tuple, list))
            or len(span) != 2
            or any(type(index) is not int or index < 0 for index in span)
            for span in spans
        ):
            raise ValueError("history rewrite proof changed_span must contain two integer ranges")
        expected = _rewrite_changed_span(before, after)
        if tuple(tuple(span) for span in spans) != expected:
            raise ValueError("history rewrite proof changed_span does not match before/after tokens")
        object.__setattr__(self, "changed_span", expected)

    @classmethod
    def create(
        cls, *, before_tokens: tuple[int, ...], after_tokens: tuple[int, ...], policy: HistoryPolicy,
    ) -> HistoryRewriteProof:
        if not isinstance(policy, HistoryPolicy):
            raise ValueError("history rewrite proof requires a HistoryPolicy")
        before, after = tuple(before_tokens), tuple(after_tokens)
        return cls(before, after, _rewrite_changed_span(before, after), msgspec.json.encode(policy))

    @property
    def policy(self) -> HistoryPolicy:
        """Return a fresh policy object from the immutable receipt snapshot."""
        return msgspec.json.decode(self.policy_json, type=HistoryPolicy)

    def validate_for(self, before_tokens: tuple[int, ...], after_tokens: tuple[int, ...]) -> None:
        if self.before_tokens != tuple(before_tokens):
            raise ValueError("history rewrite proof before_tokens differ from sampled parent history")
        if self.after_tokens != tuple(after_tokens):
            raise ValueError("history rewrite proof after_tokens differ from child prompt")
        if self.changed_span != _rewrite_changed_span(self.before_tokens, self.after_tokens):
            raise ValueError("history rewrite proof changed_span is invalid")


def _rewrite_changed_span(before: tuple[int, ...], after: tuple[int, ...]):
    if not before or not after or before == after:
        raise ValueError("history rewrite proof requires distinct nonempty token sequences")
    prefix = 0
    while prefix < min(len(before), len(after)) and before[prefix] == after[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < min(len(before) - prefix, len(after) - prefix)
        and before[len(before) - suffix - 1] == after[len(after) - suffix - 1]
    ):
        suffix += 1
    return ((prefix, len(before) - suffix), (prefix, len(after) - suffix))


def _version_spans(completion):
    return completion.weight_version_spans or ((0, len(completion.token_ids), completion.policy_version),)


def validate_completion_versions(completion, expected_version: int | None = None) -> dict[int, int]:
    tokens = completion.token_ids
    spans = _version_spans(completion)
    if type(completion.policy_version) is not int or completion.policy_version < 0:
        raise ValueError("invalid completion policy_version")
    if len(completion.behavior_logprobs) != len(tokens) or any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
        for value in completion.behavior_logprobs
    ):
        raise ValueError("behavior_logprobs must contain one finite value per token")
    counts = Counter()
    cursor = 0
    for start, end, version in spans:
        if (type(start) is not int or type(end) is not int or type(version) is not int
                or start != cursor or end <= start or end > len(tokens) or version != completion.policy_version):
            raise ValueError("invalid weight_version_spans coverage")
        counts[version] += end - start
        cursor = end
    if cursor != len(tokens):
        raise ValueError("weight_version_spans do not cover all completion tokens")
    if expected_version is not None and set(counts) != {expected_version}:
        raise ValueError("completion token versions differ from rollout policy_version")
    return dict(counts)


def require_current_turn(completion, policy_version: int) -> None:
    from titaninfra.rl.types import TokenProvenance

    if completion.policy_version != policy_version or completion.provenance is not TokenProvenance.BEHAVIOR:
        raise ValueError("latest turn requires BEHAVIOR tokens matching rollout policy_version")


def version_counts(turns: tuple[Turn, ...], config: PartialRolloutConfig | None = None) -> dict[int, int]:
    config = config or PartialRolloutConfig()
    counts = Counter()
    versions = set()
    for turn in turns:
        turn_counts = validate_completion_versions(turn.completion)
        counts.update(turn_counts)
        versions.update(turn_counts)
    if len(versions) > 1 and config.mixed_version_policy == "reject":
        raise ValueError("mixed policy versions in one trajectory")
    return dict(counts)


def sampled_prefix_length(previous: Turn, prompt: tuple[int, ...]) -> int:
    """Number of original prompt + completion tokens retained by a new prompt."""
    from itertools import chain

    held = chain(previous.prompt_token_ids, previous.completion.token_ids)
    for i, (a, b) in enumerate(zip(held, prompt, strict=False)):
        if a != b:
            return i
    return min(len(previous.prompt_token_ids) + len(previous.completion.token_ids), len(prompt))


def segments(turns: tuple[Turn, ...]) -> tuple[Segment, ...]:
    from titaninfra.rl.types import BridgeAction

    if not turns:
        return ()
    starts = [0]
    for i, t in enumerate(turns):
        if t.bridge_action is BridgeAction.FULL_RENDER:
            if not i or t.prompt_prefix_len != 0:
                raise ValueError("FULL_RENDER needs a parent and a zero prefix")
            if t.history_rewrite is not None:
                if t.compaction_event is not None:
                    raise ValueError("history rewrite cannot also carry a compaction event")
                parent = turns[i - 1]
                if t.query_start is None or (
                    parent.query_start is not None and t.query_start <= parent.query_start
                ):
                    raise ValueError("history rewrite proof requires a changed query_start")
                t.history_rewrite.validate_for(
                    parent.prompt_token_ids + parent.completion.token_ids, t.prompt_token_ids
                )
            elif t.compaction_event is None:
                raise ValueError("FULL_RENDER needs a parent and a compaction or history rewrite proof")
            starts.append(i)
        elif t.compaction_event is not None or t.history_rewrite is not None:
            raise ValueError("compaction requires FULL_RENDER")
    result = []
    for start, end in zip(starts, starts[1:] + [len(turns)], strict=True):
        prompts, outputs, versions = [], [], []
        previous = ()
        for i in range(start, end):
            t = turns[i]
            p = t.prompt_token_ids
            c = t.completion
            if not p:
                raise ValueError("missing prompt")
            validate_completion_versions(c)
            if i > start and (
                t.bridge_action is not BridgeAction.EXTEND
                or t.prompt_prefix_len != len(previous)
                or p[: len(previous)] != previous
            ):
                raise ValueError("invalid EXTEND prefix")
            if t.compaction_event is not None:
                parent = turns[i - 1]
                held = parent.prompt_token_ids + parent.completion.token_ids
                event = t.compaction_event
                receipt = getattr(event, "policy_receipt", None)
                if receipt is not None:
                    receipt.validate(c.policy_version)
                    if receipt.replaced_turn_span != (0, i - 1):
                        raise ValueError("policy compaction turn span must retain the most recent turn")
                if event.before_tokens[: len(held)] != held or event.after_tokens != p:
                    raise ValueError("compaction receipt disagrees with sampled history")
            prompts.append((len(previous), len(p)))
            previous = p + c.token_ids
            outputs.append((len(p), len(previous)))
            versions.extend((len(p) + a, len(p) + b, v) for a, b, v in _version_spans(c))
        result.append(
            Segment(
                f"{turns[0].completion.request_id}:seg-{len(result)}",
                result[-1].segment_id if result else None,
                start,
                end,
                tuple(prompts),
                tuple(outputs),
                tuple(versions),
            )
        )
    return tuple(result)


def summary_training_samples(rollout, *, episode_advantage: float, group_index: int, rollout_index: int):
    """Project opted-in summaries into separate documents using their episode's GRPO advantage."""
    from dataclasses import replace

    from titaninfra.rl.training import rollout_to_training_sample
    from titaninfra.rl.types import Turn

    samples = []
    for segment in rollout.segments:
        event = rollout.turns[segment.turn_start].compaction_event
        receipt = getattr(event, "policy_receipt", None) if event else None
        if receipt is None or not receipt.train_summary_tokens:
            continue
        receipt.validate(rollout.policy_version)
        turn = Turn(completion=receipt.completion, prompt_token_ids=receipt.prompt_token_ids)
        sample = rollout_to_training_sample(
            replace(rollout, turns=(turn,)), episode_advantage, group_index=group_index, rollout_index=rollout_index,
        )
        if receipt.completion.finish_reason == "stop":
            sample.loss_mask[-1] = False
            sample.logprobs[-1] = 0.0
            sample.advantage[-1] = 0.0
        turn_id = len(rollout.turns) + len(samples)
        samples.append(replace(sample, rollout_id=replace(sample.rollout_id, turn_id=turn_id)))
    return samples
