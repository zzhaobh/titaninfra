"""Deterministic oldest-first history pruning with exact token receipts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from titaninfra.rl.agent.policy_compactor import PolicyCompactionReceipt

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
    pinned_tokens: tuple[int, ...] = ()
    policy_receipt: PolicyCompactionReceipt | None = None

    @property
    def after_tokens(self) -> tuple[int, ...]:
        prefix = self.before_tokens[: self.replaced_span[0]]
        return prefix + self.summary_tokens + self.pinned_tokens + self.suffix_tokens

    def __post_init__(self) -> None:
        start, end = self.replaced_span
        if self.policy_receipt is not None:
            body = self.policy_receipt.summary_token_ids
            if not any(self.summary_tokens[i:i + len(body)] == body for i in range(len(self.summary_tokens))):
                raise ValueError("summary wire differs from sampled summary tokens")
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
    policy_receipt: PolicyCompactionReceipt | None = None,
    carry_forward: bool = False,
) -> tuple[HistoryWindow, CompactionEvent] | None:
    """Verify a policy's fixed replacement or select the largest fitting interaction window."""
    keeps = range(len(starts) - 1, 0, -1) if policy_receipt is None else (
        len(starts) - policy_receipt.replaced_turn_span[1],
    )
    for keep in keeps:
        if previous and starts[-keep] <= previous.end:
            continue
        if previous and previous.summary is not None and policy_receipt is None and not carry_forward:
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
        suffix_start = stop
        if window.summary is not None and window.summary.style == 'system_prefix':
            for span in rendered.token_spans:
                if span.start >= stop and span.msg_index is not None and span.msg_index < window.start:
                    suffix_start = span.end
        pinned = after[stop:suffix_start]
        end = len(before) - len(after) + suffix_start
        prior_stop = prefix
        if previous and previous.summary is not None:
            prior = renderer.render(messages, history=previous)
            if prior.token_ids != before:
                raise ValueError('prior summary does not reproduce the sampled prompt')
            prior_stop = max(s.end for s in prior.token_spans if s.msg_index == previous.start)
        if (before[:prefix] != after[:prefix] or before[end:] != after[suffix_start:] or not after[suffix_start:]
                or before[prior_stop:prior_stop + len(pinned)] != pinned):
            raise ValueError("compaction changed tokens outside the replaced interactions")
        return window, CompactionEvent(
            before_tokens=tuple(before),
            tokens_before=len(before),
            tokens_after=len(after),
            replaced_span=(prefix, end),
            suffix_tokens=after[suffix_start:],
            summary_tokens=after[prefix:stop],
            pinned_tokens=pinned,
            policy_receipt=policy_receipt,
        )
    return None
