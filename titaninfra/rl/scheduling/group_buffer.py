"""Group ownership and windowed FIFO admission for bounded asynchronous RL."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class GroupIdentity:
    run_attempt: str
    position: int
    sample_id: str
    behavior_version: int
    group_id: str

    def snapshot(self) -> dict[str, int | str]:
        return {
            "run_attempt": self.run_attempt,
            "position": self.position,
            "sample_id": self.sample_id,
            "behavior_version": self.behavior_version,
            "group_id": self.group_id,
        }


@dataclass(slots=True)
class GroupSlot[T]:
    identity: GroupIdentity
    settled: T | None = None
    selected: bool = False

    def policy_age(self, trainer_version: int) -> int:
        age = trainer_version - self.identity.behavior_version
        if age < 0:
            raise ValueError("group behavior version is ahead of the trainer")
        return age


@dataclass(slots=True)
class GroupBuffer[T]:
    """Count selected groups against capacity until their publication barrier."""

    capacity: int
    selection_span: int | None
    _slots: dict[int, GroupSlot[T]] = field(default_factory=dict, init=False)

    @property
    def available(self) -> int:
        return self.capacity - len(self._slots)

    @property
    def slots(self) -> tuple[GroupSlot[T], ...]:
        return tuple(self._slots.values())

    def acquire(self, identity: GroupIdentity) -> GroupSlot[T]:
        if self.available <= 0 or identity.position in self._slots:
            raise ValueError("group buffer full or source position already acquired")
        slot: GroupSlot[T] = GroupSlot(identity)
        self._slots[identity.position] = slot
        return slot

    def select(self) -> tuple[GroupSlot[T], bool] | None:
        pending = [slot for slot in self._slots.values() if not slot.selected]
        if not pending:
            return None
        anchor = pending[0].identity.position
        for slot in pending:
            distance = slot.identity.position - anchor
            if self.selection_span is not None and distance >= self.selection_span:
                break
            if slot.settled is not None:
                slot.selected = True
                return slot, distance != 0
        return None

    def release(self, position: int) -> None:
        del self._slots[position]


def close_cursor(
    cursor: int, committed: dict[int, str], finished: tuple[GroupIdentity, ...],
) -> tuple[int, dict[int, str]]:
    """Close contiguous positions and retain the identities beyond any gap."""
    positions = dict(committed)
    for identity in finished:
        position = identity.position
        if position < cursor or position in positions:
            raise ValueError(f"duplicate committed group source position {position}")
        positions[position] = identity.sample_id
    while cursor in positions:
        del positions[cursor]
        cursor += 1
    return cursor, positions
