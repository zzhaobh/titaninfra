"""Inkling Mini Base image replay checks at capture and after native packing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from titaninfra.rl.errors import RolloutPolicyError

if TYPE_CHECKING:
    from torchtitan.rl.trainer.batcher import TrainingMicrobatch

    from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample
    from titaninfra.rl.types import Completion


def _check_routes(routes: np.ndarray | None, rows: int, source: str) -> None:
    if routes is None or rows < 1 or routes.shape != (rows, 48, 8) or routes.dtype != np.uint8:
        raise RolloutPolicyError(f"Mini Base R3 {source} requires uint8 routes of shape ({rows}, 48, 8)")
    if routes.max() >= 128:
        raise RolloutPolicyError(f"Mini Base R3 {source} contains an expert outside [0, 128)")
    # Compare columns within a single (token, visit). An expert may recur
    # across visits of a tied layer, and slot order must never be changed.
    for slot in range(1, 8):
        if np.any(routes[..., :slot] == routes[..., slot : slot + 1]):
            raise RolloutPolicyError(f"Mini Base R3 {source} requires eight distinct experts per token and visit")


def check_mini_image_capture(completion: Completion, *, prompt_length: int) -> None:
    """Admit each generated response before truncation and group selection."""
    artifact = completion.routed_experts
    rows = prompt_length + len(completion.token_ids) - 1
    if artifact is None or artifact.dtype != "uint8" or artifact.shape != (rows, 48, 8):
        raise RolloutPolicyError(f"Mini Base R3 {completion.request_id} requires a uint8 ({rows}, 48, 8) artifact")
    _check_routes(artifact.to_numpy(), rows, completion.request_id)


def check_mini_image_packing(samples: list[ExpertReplayTrainingSample], batch: TrainingMicrobatch) -> None:
    """Follow actual token positions independently of the replay packer's offsets."""
    routes = batch.model_kwargs["routed_experts"].tensor.numpy()
    padding = batch.padding_mask.numpy()
    if padding.dtype != np.bool_ or padding.shape != (batch.input.numel(),):
        raise RolloutPolicyError("Mini Base R3 requires one boolean padding flag per packed token")
    if routes.dtype != np.int16 or routes.shape != (padding.size, 48, 8):
        raise RolloutPolicyError("Mini Base R3 packed routes must be int16 with 48 visits and 8 experts")
    positions = np.flatnonzero(~padding)
    cursor = end = 0
    for index, sample in enumerate(samples):
        rows = sample.token_ids.size - 1
        _check_routes(sample.routed_experts, rows, f"document {index}")
        span = positions[cursor : cursor + rows]
        if span.size != rows or span[-1] - span[0] + 1 != rows:
            raise RolloutPolicyError("Mini Base R3 document does not match the packed token mask")
        start = int(span[0])
        if np.any(routes[end:start] != -1):
            raise RolloutPolicyError("Mini Base R3 has routes on document padding")
        end = start + rows
        if (
            not np.array_equal(batch.input[start:end].numpy(), sample.token_ids[:-1])
            or not np.array_equal(batch.labels[start:end].numpy(), sample.token_ids[1:])
            or not np.array_equal(routes[start:end], sample.routed_experts)
        ):
            raise RolloutPolicyError(f"Mini Base R3 document {index} token, visit or top-k order changed")
        cursor += rows
    if cursor != positions.size or np.any(routes[end:] != -1):
        raise RolloutPolicyError("Mini Base R3 unexpected tokens or routes on tail padding")
