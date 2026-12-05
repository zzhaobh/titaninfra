"""Continuous multi-turn routed-experts stitch (R3).

``stitch_turn_artifacts`` folds the per-turn
:class:`~titaninfra.rl.expert_replay.RoutedExpertsArtifact` captures of one
EXTEND-bridged multi-turn rollout into the single continuous routing array the
expert-replay Batcher consumes: one read-only C-contiguous NumPy array of
shape ``(L - 1, num_layers, top_k)``, where ``L`` is the length of the
continuous token stream the training bridge accumulates — turn 0's full
``prompt + completion``, then every later turn's
``prompt_token_ids[prompt_prefix_len:] + completion``.

Row ownership mirrors the wire contract exactly. Output row ``i`` is the
routing of continuous input position ``i`` — the array describes
``continuous_token_ids[:-1]`` with NO loss-field ``[1:]`` shift. Turn 0
contributes all ``len(prompt0) + len(completion0) - 1`` of its artifact rows.
Every later turn's artifact re-captures the shared prefix, so only rows from
the previous completion's final-token boundary (row ``len(accumulated) - 1``
of its OWN artifact — the previous turn's capture ends at its penultimate
input row and never owns that boundary) through its completion's penultimate
input row (its artifact's last row) are taken: ``len(delta) + len(completion)``
rows per turn, and ``sum`` over turns is exactly ``L - 1``. Shared prefixes are
never duplicated.

Validation is strict and fail-loud (``ValueError`` before an array exists):
artifacts are all-or-none per turn (a rollout with none keeps the plain
training sample and never reaches this function); every later turn must bridge
with ``BridgeAction.EXTEND`` whose ``prompt_token_ids[:prompt_prefix_len]``
equals the accumulated sequence token-by-token; all assistant turns share one
``policy_version``; every decoded artifact is a rank-3 ``uint8``/``uint16``
array of exactly ``(len(prompt) + len(completion) - 1, num_layers, top_k)`` —
padded or truncated captures are never mixed in — whose recorded shape/dtype
agree with the payload, and all turns share one dtype. All-zero rows are legal
captured routing and pass through unchanged.

The output is normalized C-contiguous even for hand-made artifacts whose
``.npy`` payload was serialized Fortran-order (``np.load`` preserves the
stored order); the normalization never changes values.

Pure NumPy plus the canonical domain records: no torch, Monarch, vLLM or
torchstore import lives here.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from titaninfra.rl.expert_replay.artifact import RoutedExpertsArtifact
from titaninfra.rl.types import BridgeAction, Turn

__all__ = ["stitch_turn_artifacts"]

_ALLOWED_DTYPES = ("uint8", "uint16")


def stitch_turn_artifacts(
    turns: Iterable[Turn], *, num_layers: int, top_k: int
) -> np.ndarray:
    """Stitch per-turn routed-experts captures into one continuous array.

    ``turns`` are the existing :class:`~titaninfra.rl.types.Rollout` turns;
    every turn's ``Completion.routed_experts`` must carry a captured artifact
    (all-or-none). ``num_layers``/``top_k`` pin the expected
    ``(rows, num_layers, top_k)`` artifact shape. Returns a fresh read-only
    C-contiguous ``(L - 1, num_layers, top_k)`` array in the shared artifact
    dtype, where row ``i`` routes continuous input position ``i``.
    """
    for name, value in (("num_layers", num_layers), ("top_k", top_k)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    try:
        turn_list = list(turns)
    except TypeError:
        raise ValueError(
            f"turns must be an iterable of Turn records, got {turns!r}"
        ) from None
    if not turn_list:
        raise ValueError("stitch_turn_artifacts requires at least one turn, got 0")
    for index, turn in enumerate(turn_list):
        if not isinstance(turn, Turn):
            raise ValueError(
                f"turns must contain Turn records, got {type(turn).__name__} "
                f"at index {index}"
            )

    artifacts = [turn.completion.routed_experts for turn in turn_list]
    missing = [index for index, artifact in enumerate(artifacts) if artifact is None]
    if len(missing) == len(turn_list):
        raise ValueError(
            "routed_experts artifacts are all-or-none per turn: no turn carries "
            "one, so there is nothing to stitch — a rollout without captures "
            "keeps the plain training sample"
        )
    if missing:
        raise ValueError(
            "routed_experts artifacts are all-or-none per turn; turn(s) "
            f"{missing} carry none"
        )

    pieces: list[np.ndarray] = []
    accumulated: list[int] = []
    policy_version: int | None = None
    dtype_name: str | None = None
    for index, (turn, artifact) in enumerate(zip(turn_list, artifacts, strict=True)):
        completion = turn.completion
        if not turn.prompt_token_ids:
            raise ValueError(
                f"turn {index} is missing prompt_token_ids: the rollout service "
                "must pass the renderer's actual prompt ids (text "
                "re-tokenization is not allowed)"
            )
        if policy_version is None:
            policy_version = completion.policy_version
        elif completion.policy_version != policy_version:
            raise ValueError(
                f"turn {index} policy_version {completion.policy_version} does "
                f"not match turn 0 policy_version {policy_version}: stitched "
                "routing must come from one policy version"
            )
        if index > 0:
            if turn.bridge_action is not BridgeAction.EXTEND:
                raise ValueError(
                    "multi-turn stitch only accepts BridgeAction.EXTEND after "
                    f"turn 0; turn {index} has bridge_action "
                    f"{turn.bridge_action!r}"
                )
            prefix_len = turn.prompt_prefix_len
            if prefix_len is None:
                raise ValueError(
                    f"turn {index} bridge_action=EXTEND requires "
                    "prompt_prefix_len recording the verified prefix of the "
                    "accumulated sequence"
                )
            if prefix_len != len(accumulated):
                raise ValueError(
                    f"turn {index} prompt_prefix_len {prefix_len} does not "
                    f"equal the accumulated sequence length {len(accumulated)}"
                )
            if tuple(turn.prompt_token_ids[:prefix_len]) != tuple(accumulated):
                raise ValueError(
                    f"turn {index} prompt prefix diverges from the accumulated "
                    "sequence: continuous stitching requires the renderer "
                    "prompt to extend the sampled history exactly"
                )
        array = _validated_artifact_rows(
            index, turn, artifact, num_layers=num_layers, top_k=top_k
        )
        if dtype_name is None:
            dtype_name = array.dtype.name
        elif array.dtype.name != dtype_name:
            raise ValueError(
                f"turn {index} routed_experts dtype {array.dtype.name!r} does "
                f"not match turn 0 dtype {dtype_name!r}: stitched routing "
                "must share one dtype"
            )
        if index == 0:
            piece = array
            accumulated.extend(turn.prompt_token_ids)
        else:
            # Rows [0, boundary) re-capture the shared prefix and are dropped;
            # row ``boundary`` routes the previous completion's final token.
            boundary = len(accumulated) - 1
            piece = array[boundary:]
            accumulated.extend(turn.prompt_token_ids[turn.prompt_prefix_len :])
        accumulated.extend(completion.token_ids)
        pieces.append(piece)

    stitched = np.concatenate(pieces, axis=0)
    expected_rows = len(accumulated) - 1
    if stitched.shape[0] != expected_rows:
        raise RuntimeError(
            f"stitched routing rows {stitched.shape[0]} != continuous tokens - 1 "
            f"({expected_rows}): per-turn row validation is broken"
        )
    # Hand-made artifacts can carry Fortran-order .npy payloads (np.load
    # preserves the stored order; the production wire decoder re-serializes
    # C-contiguous). The stitched output is always C-contiguous regardless —
    # values are unchanged by the normalization.
    stitched = np.ascontiguousarray(stitched)
    stitched.setflags(write=False)
    return stitched


def _validated_artifact_rows(
    index: int,
    turn: Turn,
    artifact: RoutedExpertsArtifact,
    *,
    num_layers: int,
    top_k: int,
) -> np.ndarray:
    """Decode one turn's artifact and pin it to the exact wire contract."""
    expected_shape = (
        len(turn.prompt_token_ids) + len(turn.completion.token_ids) - 1,
        num_layers,
        top_k,
    )
    array = artifact.to_numpy()
    if array.ndim != 3:
        raise ValueError(
            f"turn {index} routed_experts payload must be a rank-3 "
            f"(rows, layers, top_k) array, got rank {array.ndim} with shape "
            f"{tuple(array.shape)!r}"
        )
    if tuple(array.shape) != tuple(artifact.shape):
        raise ValueError(
            f"turn {index} routed_experts recorded shape "
            f"{tuple(artifact.shape)!r} disagrees with the decoded payload "
            f"shape {tuple(array.shape)!r}"
        )
    if array.dtype.name not in _ALLOWED_DTYPES:
        raise ValueError(
            f"turn {index} routed_experts payload dtype must be one of "
            f"{_ALLOWED_DTYPES}, got {array.dtype!r}"
        )
    if array.dtype.name != artifact.dtype:
        raise ValueError(
            f"turn {index} routed_experts recorded dtype {artifact.dtype!r} "
            f"disagrees with the decoded payload dtype {array.dtype.name!r}"
        )
    if tuple(array.shape) != expected_shape:
        raise ValueError(
            f"turn {index} routed_experts shape must be {expected_shape} "
            "(prompt + completion - 1 rows, num_layers, top_k), got "
            f"{tuple(array.shape)!r}"
        )
    return array
