"""Continuous bridge from canonical domain rollouts to upstream training samples.

This module is the only RL module that may import NumPy and torchtitan: it
constructs the real upstream
:class:`torchtitan.rl.trainer.training_sample_builder.TrainingSample`
directly — no external-framework padding, no ``RLEncodedSample``, no
titaninfra copy. The
token layout of one rollout is one continuous ``prompt + completion`` stream:
turn 0 contributes the full prompt + original completion; every later
``BridgeAction.EXTEND`` turn contributes only ``prompt_token_ids[prefix_len:]``
+ its original completion. Prompt and environment-delta entries carry zero
mask/logprob/advantage; every appended assistant completion keeps its original
behavior logprobs, trains when its provenance is ``BEHAVIOR`` (``RENDERED``
tokens are preserved but masked out) and carries the scalar episode advantage.

The prompt ids come from the renderer's actual input via
``Turn.prompt_token_ids``; they are never re-tokenized from message text.
Callers pass deterministic ``group_index``/``rollout_index`` integers (the
serving layer's sequence numbers, not hashes) so the upstream
``RolloutTurnID`` stays stable and routeable; ``turn_id`` is always 0 for the
continuous segment, single- or multi-turn.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from torchtitan.rl.rollout.types import RolloutTurnID
from torchtitan.rl.trainer.training_sample_builder import TrainingSample

from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample
from titaninfra.rl.types import BridgeAction, Completion, Rollout, TokenProvenance

__all__ = ["TrainingSample", "rollout_to_training_sample"]


def rollout_to_training_sample(
    rollout: Rollout,
    advantage: float,
    *,
    group_index: int = 0,
    rollout_index: int = 0,
) -> TrainingSample:
    """Pack one trainable ``rollout`` into an upstream ``TrainingSample``.

    ``advantage`` is a finite scalar per sequence (the episode advantage for
    multi-turn rollouts); upstream stores it per-token, so it lands on the
    completion positions with prompt/delta positions at ``0.0``.
    ``group_index``/``rollout_index`` are the caller-supplied deterministic
    sibling indices for the upstream ``RolloutTurnID`` (``turn_id`` is always
    0 — the continuous segment starts at turn 0).

    The bridge and controller share ``RolloutStatus.is_trainable``: policy
    errors and length/turn truncations retain their sampled tokens and rubric
    outcome; infrastructure errors, unknown outcomes and an overlong first
    prompt never produce training samples. An empty rollout, a turn missing
    ``prompt_token_ids``, non-finite or length-mismatched behavior logprobs,
    or a non-scalar / non-finite advantage raises ``ValueError``.

    Single-turn rollouts keep the original fast path: ``prompt + original
    completion`` with the completion mask following provenance. R3: a
    completion carrying a Task 1 ``RoutedExpertsArtifact`` yields the
    :class:`ExpertReplayTrainingSample` subclass with the artifact's decoded
    rows (``len(prompt + completion) - 1`` real rows, dense layer 0 included);
    a completion without one yields the plain upstream ``TrainingSample``,
    class-for-class, so the disabled run is unchanged.

    Continuous multi-turn rollouts (more than one turn) accumulate into ONE
    sample: turn 0 contributes its full prompt + completion, and every later
    turn must bridge with ``BridgeAction.EXTEND`` whose
    ``prompt_token_ids[:prompt_prefix_len]`` exactly equals the accumulated
    sequence — only ``prompt_token_ids[prefix_len:] + completion`` is
    appended. Every assistant completion carries its original behavior
    logprobs, the episode advantage and (for ``BEHAVIOR`` provenance) the loss
    mask; appended prompt/delta spans are all-zero. This slice rejects loudly:
    a later turn that is not EXTEND (or lacks ``prompt_prefix_len``), a prefix
    length/token mismatch against the accumulated sequence, assistant turns
    whose ``policy_version`` differs from ``rollout.policy_version`` (or from
    each other), or a routed-experts artifact on any turn of a multi-turn
    rollout.
    """
    if not rollout.status.is_trainable:
        raise ValueError(
            "rollout_to_training_sample requires a trainable "
            f"rollout, got status {rollout.status.value!r}"
        )
    if not rollout.turns:
        raise ValueError("rollout_to_training_sample requires at least one turn, got 0")
    for name, index in (("group_index", group_index), ("rollout_index", rollout_index)):
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"{name} must be a nonnegative integer, got {index!r}")

    if len(rollout.turns) > 1:
        return _continuous_multi_turn_sample(
            rollout, advantage, group_index=group_index, rollout_index=rollout_index
        )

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


def _continuous_multi_turn_sample(
    rollout: Rollout,
    advantage: float,
    *,
    group_index: int,
    rollout_index: int,
) -> TrainingSample:
    """Accumulate every turn of a multi-turn EXTEND rollout into ONE sample.

    Turn 0 contributes its full prompt + completion; each later turn must
    bridge with ``BridgeAction.EXTEND`` and its
    ``prompt_token_ids[:prompt_prefix_len]`` must equal the accumulated
    sequence exactly, so only ``prompt_token_ids[prefix_len:] + completion``
    is appended. Every appended assistant completion keeps its original
    behavior logprobs and the scalar episode advantage, training under
    ``BEHAVIOR`` provenance; appended prompt/delta spans stay all-zero. All
    assistant turns must share ``rollout.policy_version`` (it covers the whole
    ``min_policy_version``/``max_policy_version`` span) and no turn may carry
    a routed-experts artifact in this slice — any violation raises
    ``ValueError`` before a sample exists.
    """
    advantage_value = _validate_advantage(advantage)

    spans: list[tuple[tuple[int, ...], Completion]] = []
    accumulated: list[int] = []
    for index, turn in enumerate(rollout.turns):
        completion = turn.completion
        if not isinstance(completion, Completion):
            raise ValueError(
                f"turn {index} completion must be a Completion, "
                f"got {type(completion).__name__}"
            )
        if not turn.prompt_token_ids:
            raise ValueError(
                f"turn {index} is missing prompt_token_ids: the rollout service "
                "must pass the renderer's actual prompt ids (text "
                "re-tokenization is not allowed)"
            )
        _validate_completion(completion)
        if completion.routed_experts is not None:
            raise ValueError(
                "multi-turn rollouts reject routed_experts artifacts in this "
                f"slice (turn {index} carries one): expert replay is "
                "single-turn only"
            )
        if completion.policy_version != rollout.policy_version:
            raise ValueError(
                "multi-turn rollouts require every assistant turn to share "
                f"the rollout policy_version {rollout.policy_version}; turn "
                f"{index} has policy_version {completion.policy_version}"
            )
        if index == 0:
            prompt_part = tuple(turn.prompt_token_ids)
        else:
            if turn.bridge_action is not BridgeAction.EXTEND:
                raise ValueError(
                    "multi-turn rollouts only accept BridgeAction.EXTEND "
                    f"after turn 0; turn {index} has bridge_action "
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
                    "equal the accumulated sequence length "
                    f"{len(accumulated)}"
                )
            if tuple(turn.prompt_token_ids[:prefix_len]) != tuple(accumulated):
                raise ValueError(
                    f"turn {index} prompt prefix diverges from the "
                    "accumulated sequence: continuous multi-turn training "
                    "requires the renderer prompt to extend the sampled "
                    "history exactly"
                )
            prompt_part = tuple(turn.prompt_token_ids[prefix_len:])
        accumulated.extend(prompt_part)
        accumulated.extend(completion.token_ids)
        spans.append((prompt_part, completion))

    length = len(accumulated)
    token_ids = np.array(accumulated, dtype=np.int64)
    loss_mask = np.zeros(length, dtype=bool)
    logprobs = np.zeros(length, dtype=np.float32)
    advantage_array = np.zeros(length, dtype=np.float32)
    position = 0
    for prompt_part, completion in spans:
        position += len(prompt_part)
        num_completion = len(completion.token_ids)
        if completion.provenance is TokenProvenance.BEHAVIOR:
            loss_mask[position : position + num_completion] = True
            logprobs[position : position + num_completion] = np.asarray(
                completion.behavior_logprobs, dtype=np.float32
            )
            advantage_array[position : position + num_completion] = advantage_value
        position += num_completion

    return TrainingSample(
        rollout_id=RolloutTurnID(
            group_id=group_index, rollout_id=rollout_index, turn_id=0
        ),
        min_policy_version=rollout.policy_version,
        max_policy_version=rollout.policy_version,
        token_ids=token_ids,
        loss_mask=loss_mask,
        logprobs=logprobs,
        advantage=advantage_array,
        images=(),
        image_placeholders=(),
    )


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
