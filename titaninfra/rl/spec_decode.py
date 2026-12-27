"""Per-request speculative decoding counters from the rollout server."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self


def _count(value: object, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


def _required(payload: Mapping[str, object], field: str) -> object:
    if field not in payload:
        raise ValueError(f"missing speculative decoding field {field}")
    return payload[field]


@dataclass(frozen=True, slots=True)
class SpecDecodeMetrics:
    """Counters with a histogram indexed by accepted drafts per step, excluding bonus tokens."""

    num_spec_tokens: int
    num_spec_steps: int
    num_draft_tokens: int
    num_verified_draft_tokens: int | None
    num_accepted_draft_tokens: int
    acceptance_histogram: tuple[int, ...]

    def __post_init__(self) -> None:
        k = _count(self.num_spec_tokens, "num_spec_tokens")
        steps = _count(self.num_spec_steps, "num_spec_steps")
        drafted = _count(self.num_draft_tokens, "num_draft_tokens")
        accepted = _count(self.num_accepted_draft_tokens, "num_accepted_draft_tokens")
        verified = self.num_verified_draft_tokens
        if verified is not None:
            _count(verified, "num_verified_draft_tokens")
            if not accepted <= verified <= drafted:
                raise ValueError("expected accepted draft tokens <= verified draft tokens <= draft tokens")
        if not accepted <= drafted <= k * steps:
            raise ValueError("expected accepted draft tokens <= draft tokens <= num_spec_tokens * num_spec_steps")

        histogram = self.acceptance_histogram
        if not isinstance(histogram, tuple) or len(histogram) != k + 1:
            raise ValueError("acceptance_histogram must be a tuple with num_spec_tokens + 1 bins")
        for item in histogram:
            _count(item, "acceptance_histogram entry")
        if sum(histogram) != steps:
            raise ValueError("acceptance_histogram counts must sum to num_spec_steps")
        if sum(index * count for index, count in enumerate(histogram)) != accepted:
            raise ValueError("acceptance_histogram weighted sum must match num_accepted_draft_tokens")

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> Self:
        """Read server or persisted counters, ignoring derived metrics."""
        histogram = _required(payload, "acceptance_histogram")
        if not isinstance(histogram, (list, tuple)):
            raise ValueError("acceptance_histogram must be an array")
        verified = payload.get("num_verified_draft_tokens")
        return cls(
            num_spec_tokens=_count(_required(payload, "num_spec_tokens"), "num_spec_tokens"),
            num_spec_steps=_count(_required(payload, "num_spec_steps"), "num_spec_steps"),
            num_draft_tokens=_count(_required(payload, "num_draft_tokens"), "num_draft_tokens"),
            num_verified_draft_tokens=None if verified is None else _count(verified, "num_verified_draft_tokens"),
            num_accepted_draft_tokens=_count(
                _required(payload, "num_accepted_draft_tokens"), "num_accepted_draft_tokens"
            ),
            acceptance_histogram=tuple(_count(item, "acceptance_histogram entry") for item in histogram),
        )

    def to_dict(self) -> dict[str, int | None | list[int]]:
        """Return the counters as JSON-native values."""
        return {
            "num_spec_tokens": self.num_spec_tokens,
            "num_spec_steps": self.num_spec_steps,
            "num_draft_tokens": self.num_draft_tokens,
            "num_verified_draft_tokens": self.num_verified_draft_tokens,
            "num_accepted_draft_tokens": self.num_accepted_draft_tokens,
            "acceptance_histogram": list(self.acceptance_histogram),
        }
