"""Synchronous simulator batches for one actor. Only observations are visible to the policy."""

from dataclasses import dataclass
from math import isfinite
from re import fullmatch
from typing import Literal, Protocol

__all__ = [
    "ActionBatch",
    "ObservationBatch",
    "ResetBatch",
    "TransitionBatch",
    "VectorEnv",
    "validate_reset",
    "validate_step",
]


def _size(name: str, values: tuple, expected: int | None = None) -> int:
    if type(values) is not tuple or not values:
        raise ValueError(f"{name} must be a nonempty tuple")
    if expected is not None and len(values) != expected:
        raise ValueError(f"{name} must have length {expected}, got {len(values)}")
    return len(values)


def _slots(slot_ids: tuple[int, ...]) -> int:
    count = _size("slot_ids", slot_ids)
    if any(type(i) is not int or i < 0 for i in slot_ids) or len(set(slot_ids)) != count:
        raise ValueError("slot_ids must be distinct nonnegative integers")
    return count


def _text(name: str, values: tuple[str, ...], count: int) -> None:
    _size(name, values, count)
    if any(type(value) is not str or not value.strip() for value in values):
        raise ValueError(f"{name} must contain nonblank strings")


def _observations(slot_ids: tuple[int, ...], observations: tuple[str, ...], state_digests: tuple[str, ...]) -> None:
    count = _slots(slot_ids)
    _text("observations", observations, count)
    _size("state_digests", state_digests, count)
    if any(type(d) is not str or not fullmatch("[0-9a-f]{64}", d) for d in state_digests):
        raise ValueError("state_digests must contain 64 lowercase hexadecimal characters per slot")


def _finite(name: str, values: tuple[float, ...]) -> None:
    if any(type(value) is not float or not isfinite(value) for value in values):
        raise ValueError(f"{name} must contain finite floats")


@dataclass(frozen=True, slots=True)
class ResetBatch:
    slot_ids: tuple[int, ...]
    scene_ids: tuple[str, ...]
    seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        count = _slots(self.slot_ids)
        _text("scene_ids", self.scene_ids, count)
        _size("seeds", self.seeds, count)
        if any(type(seed) is not int or seed < 0 for seed in self.seeds):
            raise ValueError("seeds must be nonnegative integers")


@dataclass(frozen=True, slots=True)
class ObservationBatch:
    slot_ids: tuple[int, ...]
    observations: tuple[str, ...]
    state_digests: tuple[str, ...]

    def __post_init__(self) -> None:
        _observations(self.slot_ids, self.observations, self.state_digests)


@dataclass(frozen=True, slots=True)
class ActionBatch:
    """One rectangular [batch, horizon, action_dim] tensor represented by immutable tuples."""

    slot_ids: tuple[int, ...]
    actions: tuple[tuple[tuple[float, ...], ...], ...]

    def __post_init__(self) -> None:
        _size("actions", self.actions, _slots(self.slot_ids))
        horizon = dimension = None
        for chunk in self.actions:
            horizon = _size("actions horizon", chunk, horizon)
            for action in chunk:
                dimension = _size("actions dimension", action, dimension)
                _finite("actions", action)


@dataclass(frozen=True, slots=True)
class TransitionBatch:
    """One reward per executed action prefix. Preserve both stop flags if they coincide."""

    slot_ids: tuple[int, ...]
    observations: tuple[str, ...]
    state_digests: tuple[str, ...]
    rewards: tuple[float, ...]
    executed_lengths: tuple[int, ...]
    terminated: tuple[bool, ...]
    truncated: tuple[bool, ...]

    def __post_init__(self) -> None:
        _observations(self.slot_ids, self.observations, self.state_digests)
        count = len(self.slot_ids)
        _size("rewards", self.rewards, count)
        _finite("rewards", self.rewards)
        _size("executed_lengths", self.executed_lengths, count)
        if any(type(n) is not int or n <= 0 for n in self.executed_lengths):
            raise ValueError("executed_lengths must be positive integers")
        for name, flags in (("terminated", self.terminated), ("truncated", self.truncated)):
            _size(name, flags, count)
            if any(type(flag) is not bool for flag in flags):
                raise ValueError(f"{name} must contain booleans")


class VectorEnv(Protocol):
    """An adapter must leave every omitted slot unchanged, including its clock and RNG.

    A fixed-size backend needs a verified mask before declaring partial support.
    Match out-of-order completions by ID and return rows in the original request order.
    Fixed-width adapters can set a positive integer `action_dim` on the engine
    so the service rejects malformed policy output before dispatch.
    """

    supports_partial_steps: Literal[True]

    def reset(self, batch: ResetBatch) -> ObservationBatch:
        """Initialize independent scenes only in the requested slots."""
        ...

    def step(self, batch: ActionBatch) -> TransitionBatch:
        """Stop each slot at its first terminal or truncated step."""
        ...

    def close(self) -> None:
        """Drain pending work and release resources. Repeated calls must be safe."""
        ...


def validate_reset(request: ResetBatch, response: ObservationBatch) -> None:
    if type(request) is not ResetBatch or type(response) is not ObservationBatch:
        raise ValueError("reset requires a ResetBatch and an ObservationBatch")
    # Deserialization can bypass dataclass initializers.
    request.__post_init__()
    response.__post_init__()
    if request.slot_ids != response.slot_ids:
        raise ValueError("reset response slot_ids must match the request in order")


def validate_step(request: ActionBatch, response: TransitionBatch) -> None:
    if type(request) is not ActionBatch or type(response) is not TransitionBatch:
        raise ValueError("step requires an ActionBatch and a TransitionBatch")
    request.__post_init__()
    response.__post_init__()
    if request.slot_ids != response.slot_ids:
        raise ValueError("step response slot_ids must match the request in order")
    horizon = len(request.actions[0])
    for i, n in enumerate(response.executed_lengths):
        if n > horizon:
            raise ValueError(f"executed_lengths[{i}] exceeds action horizon {horizon}")
        if n < horizon and not (response.terminated[i] or response.truncated[i]):
            raise ValueError(f"executed_lengths[{i}] is short without termination or truncation")
