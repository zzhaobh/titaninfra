"""Single-turn bridge from canonical domain rollouts to upstream training samples.

This module is the only RL module that may import NumPy and torchtitan: it
constructs the real upstream
:class:`torchtitan.rl.trainer.training_sample_builder.TrainingSample`
directly — no external-framework padding, no ``RLEncodedSample``, no
titaninfra copy. The
token layout is ``prompt + original completion``: prompt entries carry zero
mask/logprob/advantage, completion logprobs stay the original behavior
logprobs, and the completion mask follows provenance (``BEHAVIOR`` trains,
``RENDERED`` tokens are preserved but masked out).

The prompt ids come from the renderer's actual input via
``Turn.prompt_token_ids``; they are never re-tokenized from message text.
Callers pass deterministic ``group_index``/``rollout_index`` integers (the
serving layer's sequence numbers, not hashes) so the upstream
``RolloutTurnID`` stays stable and routeable.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from torchtitan.rl.rollout.types import RolloutTurnID
from torchtitan.rl.trainer.training_sample_builder import TrainingSample

from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample
from titaninfra.rl.types import Completion, Rollout, TokenProvenance

__all__ = ["TrainingSample", "rollout_to_training_sample"]


def rollout_to_training_sample(
    rollout: Rollout,
    advantage: float,
    *,
    group_index: int = 0,
    rollout_index: int = 0,
) -> TrainingSample:
    """Pack one trainable single-turn ``rollout`` into an upstream ``TrainingSample``.

    ``advantage`` is a finite scalar per sequence; upstream stores it
    per-token, so it lands on the completion positions with prompt positions
    at ``0.0``. ``group_index``/``rollout_index`` are the caller-supplied
    deterministic sibling indices for the upstream ``RolloutTurnID``
    (``turn_id`` is always 0 for a single-turn rollout).

    The bridge and controller share ``RolloutStatus.is_trainable``: policy
    errors and length/turn truncations retain their sampled tokens and rubric
    outcome; infrastructure errors, unknown outcomes and an overlong first
    prompt never produce training samples. A turn count other than one, an
    empty turn or completion, missing ``prompt_token_ids``, non-finite or
    length-mismatched behavior logprobs, or a non-scalar / non-finite
    advantage raises ``ValueError``.

    R3: a completion carrying a Task 1 ``RoutedExpertsArtifact`` yields the
    :class:`ExpertReplayTrainingSample` subclass with the artifact's decoded
    rows (``len(prompt + completion) - 1`` real rows, dense layer 0 included);
    a completion without one yields the plain upstream ``TrainingSample``,
    class-for-class, so the disabled run is unchanged.
    """
    if not rollout.status.is_trainable:
        raise ValueError(
            "rollout_to_training_sample requires a trainable single-turn "
            f"rollout, got status {rollout.status.value!r}"
        )
    if len(rollout.turns) != 1:
        raise ValueError(
            "rollout_to_training_sample is strictly single-turn: expected "
            f"exactly 1 turn, got {len(rollout.turns)}"
        )
    for name, index in (("group_index", group_index), ("rollout_index", rollout_index)):
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"{name} must be a nonnegative integer, got {index!r}")

    turn = rollout.turns[0]
    completion = turn.completion
    if not isinstance(completion, Completion):
        raise ValueError(
            f"turn completion must be a Completion, got {type(completion).__name__}"
        )
    if not turn.prompt_token_ids:
        raise ValueError(
            "turn is missing prompt_token_ids: the rollout service must "
            "pass the renderer's actual prompt ids (text re-tokenization "
            "is not allowed)"
        )
    _validate_completion(completion)
    advantage_value = _validate_advantage(advantage)

    num_prompt = len(turn.prompt_token_ids)
    num_completion = len(completion.token_ids)
    length = num_prompt + num_completion
    trains = completion.provenance is TokenProvenance.BEHAVIOR

    token_ids = np.array([*turn.prompt_token_ids, *completion.token_ids], dtype=np.int64)
    loss_mask = np.zeros(length, dtype=bool)
    logprobs = np.zeros(length, dtype=np.float32)
    advantage_array = np.zeros(length, dtype=np.float32)
    if trains:
        loss_mask[num_prompt:] = True
        logprobs[num_prompt:] = np.asarray(completion.behavior_logprobs, dtype=np.float32)
        advantage_array[num_prompt:] = advantage_value

    sample_kwargs: dict[str, Any] = dict(
        rollout_id=RolloutTurnID(
            group_id=group_index, rollout_id=rollout_index, turn_id=0
        ),
        min_policy_version=completion.policy_version,
        max_policy_version=completion.policy_version,
        token_ids=token_ids,
        loss_mask=loss_mask,
        logprobs=logprobs,
        advantage=advantage_array,
        images=(),
        image_placeholders=(),
    )
    if completion.routed_experts is not None:
        sample_kwargs["routed_experts"] = completion.routed_experts.to_numpy()
        return ExpertReplayTrainingSample(**sample_kwargs)
    return TrainingSample(**sample_kwargs)


def _validate_completion(completion: Completion) -> None:
    """Re-check the completion fields the bridge consumes, not trusting foreign records."""
    if not completion.token_ids:
        raise ValueError("turn completion token_ids must be nonempty")
    if len(completion.behavior_logprobs) != len(completion.token_ids):
        raise ValueError(
            "completion behavior_logprobs must have exactly one entry per "
            f"token_id ({len(completion.behavior_logprobs)} logprobs for "
            f"{len(completion.token_ids)} tokens)"
        )
    for logprob in completion.behavior_logprobs:
        if not math.isfinite(logprob):
            raise ValueError(f"completion behavior_logprobs must be finite, got {logprob!r}")


def _validate_advantage(advantage: float) -> float:
    if isinstance(advantage, bool) or not isinstance(advantage, (int, float)):
        raise ValueError(f"advantage must be a finite scalar, got {advantage!r}")
    advantage_value = float(advantage)
    if not math.isfinite(advantage_value):
        raise ValueError(f"advantage must be a finite scalar, got {advantage!r}")
    return advantage_value
