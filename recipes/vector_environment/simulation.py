"""One-dimensional position control. Importing the factory never selects a device."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Literal, Never

if TYPE_CHECKING:
    from torch import Tensor

    from titaninfra.rl.environments.vector import ActionBatch, ObservationBatch, ResetBatch, TransitionBatch, VectorEnv
    from titaninfra.rl.types import Completion, Sample

VERSION = "position-v1"
MAX_STEPS = 8
TOLERANCE = 0.125
INSTRUCTION = (
    "Move x to zero. Answer only with a JSON array containing one number, e.g. [-1] or [0.5]. "
    "Each action adds the number to x, clipped to a displacement between -1 and 1. "
    f"Reach |x| <= {TOLERANCE} within {MAX_STEPS} moves. Fewer moves score higher."
)


def scenes() -> Iterator[Sample]:
    """A stable stream with room for draws that yield no optimizer update."""
    from titaninfra.rl.types import Sample

    for index in range(32):
        yield Sample(
            sample_id=f"position-{index:02d}",
            messages=({"role": "user", "content": INSTRUCTION},),
            metadata={"scene_seed": index},
        )


def require_private_score(sample: Sample, completion: Completion) -> Never:
    """The vector service is the only authority for this reward."""
    raise RuntimeError("Position control requires a verified session score")


@dataclass(slots=True)
class _Scene:
    name: str
    seed: int
    steps: int = 0

    def start(self) -> float:
        # Neither slot assignment nor policy sampling randomness selects the scene.
        key = json.dumps([self.name, self.seed]).encode()
        return (-4.0, -3.0, -2.0, 2.0, 3.0, 4.0)[sha256(key).digest()[0] % 6]

    def digest(self, x: float) -> str:
        state = [VERSION, self.name, self.seed, self.steps, x]
        return sha256(json.dumps(state, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


class PositionEnv:
    """Own one position tensor. Only selected live slots advance at each call."""

    supports_partial_steps: Literal[True] = True
    action_dim = 1

    def __init__(self, device: str, capacity: int) -> None:
        import torch

        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if torch.device(device).type not in ("cpu", "cuda"):
            raise ValueError("PositionEnv requires an explicit CPU or CUDA device")
        storage = torch.zeros(capacity, dtype=torch.float64, device=device)
        self.device = str(storage.device)
        self._positions: Tensor | None = storage
        self._active: dict[int, _Scene] = {}

    def _select(self, slots: tuple[int, ...]) -> tuple[Tensor, Tensor]:
        import torch

        if self._positions is None:
            raise RuntimeError("PositionEnv is closed")
        if max(slots) >= len(self._positions):
            raise ValueError("slot exceeds environment capacity")
        return self._positions, torch.tensor(slots, dtype=torch.long, device=self._positions.device)

    def _observe(self, slots: tuple[int, ...], positions: list[float]) -> ObservationBatch:
        from titaninfra.rl.environments.vector import ObservationBatch

        observations, digests = [], []
        for slot, x in zip(slots, positions, strict=True):
            scene = self._active[slot]
            observations.append(json.dumps({"x": x, "steps": scene.steps}))
            digests.append(scene.digest(x))
        return ObservationBatch(slots, tuple(observations), tuple(digests))

    def reset(self, batch: ResetBatch) -> ObservationBatch:
        slots = batch.slot_ids
        storage, indices = self._select(slots)
        states = [_Scene(name, seed) for name, seed in zip(batch.scene_ids, batch.seeds, strict=True)]
        positions = [state.start() for state in states]
        storage.index_copy_(0, indices, storage.new_tensor(positions))
        self._active.update(zip(slots, states, strict=True))
        return self._observe(slots, positions)

    def step(self, batch: ActionBatch) -> TransitionBatch:
        import torch

        from titaninfra.rl.environments.vector import TransitionBatch

        slots = batch.slot_ids
        if any(len(chunk) != 1 or len(chunk[0]) != 1 for chunk in batch.actions):
            raise ValueError("PositionEnv requires one action with one coordinate per slot")
        storage, indices = self._select(slots)
        if any(slot not in self._active for slot in slots):
            raise ValueError("reset every slot before stepping or after an episode ends")

        before = storage.index_select(0, indices)
        delta = before.new_tensor(batch.actions).reshape(-1).clamp(-1, 1)
        after = before + delta
        hit = after.abs() <= TOLERANCE
        reward = before.abs() - after.abs() - 1 / 16 + hit
        storage.index_copy_(0, indices, after)
        # Transfer one compact batch for the text interface, not one scalar per slot.
        positions, rewards, hits = torch.stack((after, reward, hit)).tolist()
        for slot in slots:
            self._active[slot].steps += 1
        observed = self._observe(slots, positions)
        terminated = tuple(map(bool, hits))
        truncated = tuple(
            self._active[slot].steps == MAX_STEPS and not done for slot, done in zip(slots, terminated, strict=True)
        )
        for slot, done, timed_out in zip(slots, terminated, truncated, strict=True):
            if done or timed_out:
                del self._active[slot]
        return TransitionBatch(
            slot_ids=slots,
            observations=observed.observations,
            state_digests=observed.state_digests,
            rewards=tuple(rewards),
            executed_lengths=(1,) * len(slots),
            terminated=terminated,
            truncated=truncated,
        )

    def close(self) -> None:
        self._active.clear()
        self._positions = None


def build(device: str, capacity: int) -> VectorEnv:
    """Bind exactly the requested device. A failed CUDA allocation propagates to the actor."""
    return PositionEnv(device, capacity)
