"""Compact host metadata for labels owned by one sampled request."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PackedResponseSpan:
    start: int
    stop: int
    request_id: str
    turn_index: int | None = None
    segment_index: int | None = None
    behavior_version: int | None = None
    policy_age: int | None = None
