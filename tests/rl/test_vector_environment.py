"""CPU contract tests. The simulator adapter lives only in this test module."""

from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
from typing import Literal

import pytest

from titaninfra.rl.environments.vector import (
    ActionBatch,
    ObservationBatch,
    ResetBatch,
    TransitionBatch,
    VectorEnv,
    validate_reset,
    validate_step,
)


class _Counter:
    """Independent slots advance along an axis until reaching 4 or spending three ticks."""

    supports_partial_steps: Literal[True] = True

    def __init__(self):
        self.states = {}
        self.closed = False
        self.completions = []

    def _read(self, slot):
        scene, position, ticks = self.states[slot]
        digest = sha256(repr((scene, position, ticks)).encode()).hexdigest()
        return f"{position:g}", digest

    def reset(self, batch: ResetBatch) -> ObservationBatch:
        assert not self.closed
        for slot, scene, seed in zip(batch.slot_ids, batch.scene_ids, batch.seeds, strict=True):
            self.states[slot] = scene, float(seed), 0
        observations, digests = zip(*(self._read(i) for i in batch.slot_ids), strict=True)
        return ObservationBatch(batch.slot_ids, observations, digests)

    def step(self, batch: ActionBatch) -> TransitionBatch:
        assert not self.closed
        # A single request per active slot. Simulate completion in reverse order.
        finished = {}
        for slot, chunk in zip(reversed(batch.slot_ids), reversed(batch.actions), strict=True):
            scene, start, ticks = self.states[slot]
            assert ticks < 3 and start < 4.0
            position = start
            for length, (forward, backward) in enumerate(chunk, 1):
                position += forward - backward
                ticks += 1
                if position >= 4.0 or ticks >= 3:
                    break
            self.states[slot] = scene, position, ticks
            self.completions.append(slot)
            finished[slot] = (*self._read(slot), position - start, length, position >= 4.0, ticks >= 3)
        fields = zip(*(finished[slot] for slot in batch.slot_ids), strict=True)
        return TransitionBatch(batch.slot_ids, *fields)

    def close(self) -> None:
        self.states.clear()
        self.closed = True


def _reset(env: VectorEnv, slots, seed):
    request = ResetBatch(slots, ("table",) * len(slots), (seed,) * len(slots))
    response = env.reset(request)
    validate_reset(request, response)
    return response


def _step(env: VectorEnv, slots, actions):
    request = ActionBatch(slots, actions)
    response = env.step(request)
    validate_step(request, response)
    return response


def test_partial_batches_match_scalar_trajectories_and_preserve_waiting_slots():
    env = _Counter()
    slots = (7, 0, 3)
    scalar = {i: _Counter() for i in slots}
    start = _reset(env, slots, 1)
    assert env.supports_partial_steps is True and len(set(start.state_digests)) == 1
    for i in slots:
        assert _reset(scalar[i], (i,), 1).state_digests == start.state_digests[:1]

    def compare(active, actions):
        actual = _step(env, active, actions)
        rows = [_step(scalar[i], (i,), (chunk,)) for i, chunk in zip(active, actions, strict=True)]
        for name in ("observations", "state_digests", "rewards", "executed_lengths", "terminated", "truncated"):
            assert getattr(actual, name) == tuple(getattr(row, name)[0] for row in rows)
        assert env.states == {i: scalar[i].states[i] for i in slots}
        return actual

    fast = ((3.0, 0.0), (99.0, 0.0))
    slow = ((1.0, 0.0), (2.0, 1.0))
    result = compare((3, 7), (fast, slow))
    assert env.completions == [7, 3]
    assert result.observations == ("4", "3") and result.rewards == (3.0, 2.0)
    assert result.executed_lengths == (1, 2) and result.terminated == (True, False)
    assert result.truncated == (False, False)
    assert _reset(env, (3,), 0) == _reset(scalar[3], (3,), 0)
    assert env.states == {i: scalar[i].states[i] for i in slots}

    result = compare((7, 0, 3), (slow, slow, slow))
    assert result.terminated == result.truncated == (True, False, False)
    assert result.executed_lengths == (1, 2, 2)
    final = compare((3,), (slow,))
    assert final.truncated == (True,) and final.terminated == (False,)
    assert final.executed_lengths == (1,) and final.rewards == (1.0,)
    env.close()
    env.close()
    assert env.closed and not env.states


_SLOTS = (3, 1)
_TEXT = ("a", "b")
_DIGESTS = ("a" * 64, "b" * 64)
_CHUNK = ((1.0, 2.0), (3.0, 4.0))
_RESET = ResetBatch(_SLOTS, _TEXT, (0, 1))
_OBS = ObservationBatch(_SLOTS, _TEXT, _DIGESTS)
_ACTION = ActionBatch(_SLOTS, (_CHUNK, _CHUNK))
_RESULT = TransitionBatch(_SLOTS, _TEXT, _DIGESTS, (1.0, -1.0), (2, 1), (False, True), (False, False))


@pytest.mark.parametrize("record", [_RESET, _OBS, _ACTION, _RESULT])
def test_records_are_frozen_slotted_and_require_distinct_nonnegative_slots(record):
    assert not hasattr(record, "__dict__")
    with pytest.raises(FrozenInstanceError):
        record.slot_ids = (1, 2)
    for bad in ([], (), [3, 1], (1, 1), (-1, 1), (False, 1), ("3", 1), (3.0, 1)):
        with pytest.raises(ValueError, match="slot_ids"):
            replace(record, slot_ids=bad)


@pytest.mark.parametrize(
    ("record", "field", "invalid"),
    [
        (_RESET, "scene_ids", (("a",), (" ", "a"), (1, "a"), ["a", "b"])),
        (_RESET, "seeds", ((1,), (0, -1), (True, 1), (0, 1.0))),
        (_OBS, "observations", (("a",), ("a", None), ("a", " "))),
        (_RESULT, "state_digests", (("a" * 64,), ("0" * 63, "0" * 64), ("A" * 64, "0" * 64), ("g" * 64, "0" * 64))),
        (_RESULT, "rewards", ((0.0,), (1, 0.0), (True, 0.0), (0.0, float("inf")), (0.0, float("nan")))),
        (_RESULT, "executed_lengths", ((1,), (0, 2), (-1, 2), (1.0, 1), (2, True))),
        (_RESULT, "terminated", ((False,), (1, False), [True, False])),
        (_RESULT, "truncated", ((False,), (True, 0), (None, True))),
    ],
)
def test_record_columns_are_strict_and_aligned(record, field, invalid):
    for values in invalid:
        with pytest.raises(ValueError, match=field):
            replace(record, **{field: values})


@pytest.mark.parametrize(
    "actions",
    [
        (_CHUNK,),
        [_CHUNK, _CHUNK],
        ((), _CHUNK),
        (((), ()), _CHUNK),
        (_CHUNK, _CHUNK[:1]),
        (_CHUNK, ((1.0,), (2.0,))),
        (_CHUNK, ((1.0, 2.0), (3.0,))),
        (_CHUNK, ([1.0, 2.0], (3.0, 4.0))),
        *[(_CHUNK, ((1.0, 2.0), (3.0, bad))) for bad in (1, True, "2", float("nan"), float("-inf"))],
    ],
)
def test_actions_require_rectangular_finite_vectors(actions):
    with pytest.raises(ValueError, match="actions"):
        ActionBatch(_SLOTS, actions)


def test_reply_must_match_operation_slot_order_and_executed_prefix():
    for slots in ((1, 3), (3, 2)):
        with pytest.raises(ValueError, match="slot_ids"):
            validate_reset(_RESET, replace(_OBS, slot_ids=slots))
        with pytest.raises(ValueError, match="slot_ids"):
            validate_step(_ACTION, replace(_RESULT, slot_ids=slots))
    with pytest.raises(ValueError, match="ObservationBatch"):
        validate_reset(_RESET, _RESULT)
    with pytest.raises(ValueError, match="TransitionBatch"):
        validate_step(_ACTION, _OBS)
    with pytest.raises(ValueError, match="horizon"):
        validate_step(_ACTION, replace(_RESULT, executed_lengths=(2, 3)))
    with pytest.raises(ValueError, match="short"):
        validate_step(_ACTION, replace(_RESULT, executed_lengths=(1, 2)))


def test_validate_rechecks_records_restored_without_constructors():
    request = replace(_RESET)
    object.__setattr__(request, "slot_ids", (3, True))  # Equal to (3, 1) in Python.
    with pytest.raises(ValueError, match="slot_ids"):
        validate_reset(request, _OBS)
    response = replace(_RESULT)
    object.__setattr__(response, "rewards", (1.0, float("nan")))
    with pytest.raises(ValueError, match="rewards"):
        validate_step(_ACTION, response)
