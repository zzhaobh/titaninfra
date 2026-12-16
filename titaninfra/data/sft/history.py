"""Fixed interaction windows for append-only message histories."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from titaninfra.data.schema import HistoryPolicy, HistorySummaryBlock
from titaninfra.data.sft import capabilities as caps
from titaninfra.data.sft.types import NormalizedSample

Summarizer = Callable[[tuple[Mapping[str, Any], ...]], str]
_STYLES = {
    "system_prefix": caps.FEATURE_HISTORY_SUMMARY_SYSTEM_PREFIX,
    "latest_reminder": caps.FEATURE_HISTORY_SUMMARY_LATEST_REMINDER,
    "ephemeral_block": caps.FEATURE_HISTORY_SUMMARY_EPHEMERAL_BLOCK,
}


def history_features(policy: HistoryPolicy | None, styles: set[str]) -> set[str]:
    required = set()
    if policy is not None:
        actions = {item.action for item in policy.per_type.values()}
        if policy.keep_last_n is not None or "drop" in actions:
            required.add(caps.FEATURE_HISTORY_POLICY_DROP)
        if "summarize" in actions:
            required.add(caps.FEATURE_HISTORY_POLICY_SUMMARIZE)
        if policy.insert_summary:
            required.add(caps.FEATURE_HISTORY_SUMMARY_BLOCK)
    for style in styles:
        if style not in _STYLES:
            raise ValueError(f"invalid history summary style: {style!r}")
        required.update((caps.FEATURE_HISTORY_SUMMARY_BLOCK, _STYLES[style]))
    return required


def require_normalized_history(family: str, sample: NormalizedSample) -> None:
    """Validate supplied summaries and the routed encoder's history support."""
    styles = set()
    summary_count = 0
    for message in sample.messages:
        for block in message.blocks:
            if not isinstance(block, HistorySummaryBlock):
                continue
            summary_count += 1
            if not isinstance(block.text, str) or not block.text.strip():
                raise ValueError("history summary must be nonempty text")
            if type(block.compressed_turn_count) is not int or block.compressed_turn_count < 0:
                raise ValueError("compressed_turn_count must be a nonnegative integer")
            if not isinstance(block.style, str):
                raise ValueError(f"invalid history summary style: {block.style!r}")
            styles.add(block.style)
    if len(styles) > 1:
        raise ValueError(f"conflicting history summary styles: {sorted(styles)}")
    if summary_count > 1:
        raise ValueError("at most one HistorySummaryBlock is supported per sample")
    if sample.history_policy is not None and sample.history_policy.insert_summary and not styles:
        raise ValueError("insert_summary requires a supplied HistorySummaryBlock")
    require_history(family, sample.history_policy, styles)


def require_history(family: str, policy: HistoryPolicy | None, styles: set[str]) -> None:
    from titaninfra.data.sft.dispatch import _get_supported_features

    required = history_features(policy, styles)
    if required:
        missing = required.difference(_get_supported_features(family) or ())
        if missing:
            raise ValueError(f"{family} lacks history capabilities: {sorted(missing)}")


def summary_style(family: str) -> str:
    from titaninfra.data.sft.dispatch import _get_supported_features

    features = _get_supported_features(family) or ()
    style = next((name for name, feature in _STYLES.items() if feature in features), 'system_prefix')
    require_history(family, HistoryPolicy(insert_summary=True), {style})
    return style


@dataclass(frozen=True, slots=True)
class HistoryWindow:
    """Freeze the replaced range so later extensions preserve the sampled prefix."""

    start: int
    end: int
    policy: HistoryPolicy
    summary: HistorySummaryBlock | None = None

    @classmethod
    def resolve(
        cls, messages: Sequence[Mapping[str, Any]], starts: Sequence[int], policy: HistoryPolicy,
        *, family: str, summarize: Summarizer | None = None,
    ) -> HistoryWindow:
        keep = policy.keep_last_n
        if type(keep) is not int or not 0 < keep < len(starts) or policy.per_type or policy.insert_summary:
            raise ValueError("interaction selection requires a keep_last_n policy with removable history")
        start, end = starts[0], starts[-keep]
        if not 0 <= start < end < len(messages):
            raise ValueError("invalid history boundaries")
        if summarize is None:
            require_history(family, policy, set())
            return cls(start, end, policy)
        insertion = HistoryPolicy(insert_summary=True)
        style = summary_style(family)
        text = summarize(tuple(messages[start:end]))
        if not isinstance(text, str) or not text.strip():
            raise ValueError("history summary must be nonempty text")
        return cls(start, end, insertion, HistorySummaryBlock(
            text=text, compressed_turn_count=len(starts) - keep, style=style, weight=0.0,
        ))
