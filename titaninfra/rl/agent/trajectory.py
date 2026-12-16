from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .config import PartialRolloutConfig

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


def version_counts(turns: tuple[Turn, ...], config: PartialRolloutConfig | None = None) -> dict[int, int]:
    config = config or PartialRolloutConfig()
    counts = Counter()
    for turn in turns:
        if not turn.completion.weight_version_spans:
            raise ValueError("missing verified weight_version_spans")
        for start, end, version in turn.completion.weight_version_spans:
            counts[version] += end - start
    if len(counts) > 1 and config.mixed_version_policy == "reject":
        raise ValueError("mixed policy versions in one trajectory")
    return dict(counts)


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
            if not p or not c.weight_version_spans:
                raise ValueError("missing prompt or verified weight_version_spans")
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
                if event.before_tokens[: len(held)] != held or event.after_tokens != p:
                    raise ValueError("compaction receipt disagrees with sampled history")
            prompts.append((len(previous), len(p)))
            previous = p + c.token_ids
            outputs.append((len(p), len(previous)))
            versions.extend((len(p) + a, len(p) + b, v) for a, b, v in c.weight_version_spans)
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
