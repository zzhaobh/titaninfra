"""Deterministic oldest-first history pruning with exact token receipts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from titaninfra.data.schema import HistoryPolicy
from titaninfra.data.sft import normalize
from titaninfra.data.sft.history import HistoryWindow, Summarizer


@dataclass(frozen=True, slots=True)
class CompactionEvent:
    """Receipt proving that complete middle interactions were replaced."""

    before_tokens: tuple[int, ...]
    tokens_before: int
    tokens_after: int
    replaced_span: tuple[int, int]
    suffix_tokens: tuple[int, ...]
    summary_tokens: tuple[int, ...] = ()
    reason: str = "token_budget"

    @property
    def after_tokens(self) -> tuple[int, ...]:
        return self.before_tokens[: self.replaced_span[0]] + self.summary_tokens + self.suffix_tokens

    def __post_init__(self) -> None:
        start, end = self.replaced_span
        if (
            self.tokens_before != len(self.before_tokens)
            or not 0 <= start < end < self.tokens_before
            or self.before_tokens[end:] != self.suffix_tokens
            or self.tokens_after != len(self.after_tokens)
            or self.tokens_after >= self.tokens_before
            or self.reason != "token_budget"
        ):
            raise ValueError("invalid compaction token receipt")


def _common_prefix_len(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    limit = min(len(left), len(right))
    for index in range(limit):
        if left[index] != right[index]:
            return index
    return limit


def compact(
    renderer: Any,
    messages: tuple[Any, ...],
    starts: tuple[int, ...],
    before: tuple[int, ...],
    trigger: int,
    *,
    previous: HistoryWindow | None = None,
    summarize: Summarizer | None = None,
) -> tuple[HistoryWindow, CompactionEvent] | None:
    """Choose the largest fitting interaction window and prove the token replacement."""
    for keep in range(len(starts) - 1, 0, -1):
        if previous and starts[-keep] <= previous.end:
            continue
        if previous and previous.summary is not None:
            raise ValueError("repeated summary compaction requires composing the prior summary window")
        window = normalize.resolve_history_window(
            messages, starts, HistoryPolicy(keep_last_n=keep), family=renderer.family, summarize=summarize,
        )
        rendered = renderer.render(messages, history=window)
        after = tuple(rendered.token_ids)
        if not after or len(after) >= len(before) or len(after) > trigger:
            continue
        if window.summary is None:
            prefix = stop = _common_prefix_len(before, after)
        else:
            spans = [span for span in rendered.token_spans if span.msg_index == window.start]
            if not spans or any(
                span.role not in ("system", "latest_reminder") or span.loss_scale != 0 for span in spans
            ):
                raise ValueError("missing or trainable summary token spans")
            prefix, stop = spans[0].start, spans[-1].end
            if stop <= prefix or sum(s.end - s.start for s in spans) != stop - prefix:
                raise ValueError("summary must form one contiguous token range")
        end = len(before) - len(after) + stop
        if before[:prefix] != after[:prefix] or before[end:] != after[stop:] or not after[stop:]:
            raise ValueError("compaction changed tokens outside the replaced interactions")
        return window, CompactionEvent(
            before_tokens=tuple(before),
            tokens_before=len(before),
            tokens_after=len(after),
            replaced_span=(prefix, end),
            suffix_tokens=after[stop:],
            summary_tokens=after[prefix:stop],
        )
    return None
