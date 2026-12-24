from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from titaninfra.config import PartialRolloutConfig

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
            if not i or t.prompt_prefix_len != 0 or t.compaction_event is None:
                raise ValueError("FULL_RENDER needs a parent and a compaction receipt")
            starts.append(i)
        elif t.compaction_event is not None:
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
                if event.policy_receipt is not None:
                    receipt = event.policy_receipt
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
        receipt = event.policy_receipt if event else None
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
