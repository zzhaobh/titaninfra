"""Continuous bridge from canonical domain rollouts to upstream training samples.

This bridge constructs the upstream
:class:`torchtitan.rl.trainer.training_sample_builder.TrainingSample`
directly — no external-framework padding, no ``RLEncodedSample``, no
titaninfra copy. The
token layout of one rollout is one continuous ``prompt + completion`` stream:
turn 0 contributes the full prompt + original completion; every later
``BridgeAction.EXTEND`` turn contributes only ``prompt_token_ids[prefix_len:]``
+ its original completion. Prompt and environment-delta entries carry zero
mask/logprob/advantage. Only ``BEHAVIOR`` tokens at the rollout version carry
loss, original logprobs and the scalar episode advantage. Explicit ``latest_only``
admission preserves older completions as masked causal context.

The prompt ids come from the renderer's actual input via
``Turn.prompt_token_ids``; they are never re-tokenized from message text.
Callers pass deterministic ``group_index``/``rollout_index`` integers (the
serving layer's sequence numbers, not hashes) so the upstream
``RolloutTurnID`` stays stable and routeable; ``turn_id`` is always 0 for the
continuous segment, single- or multi-turn.

R3 routed-experts captures are all-or-none per turn: a single-turn capture
rides its sample verbatim, an all-captured multi-turn EXTEND chain is folded
by the Task 5 continuous stitch into ONE ``(L - 1, num_layers, top_k)``
routing array over the identical continuous stream, an all-absent chain
keeps the plain upstream sample class-for-class, and a mixed chain fails
loudly naming the missing turns.

The actor-critic bridge (:func:`rollout_to_actor_critic_training_sample`)
reuses the exact same packing with a ``0.0`` scalar-advantage placeholder —
token ids, loss mask and behavior logprobs are identical to the critic-free
bridge by construction — and adds the value fields on
:class:`ActorCriticTrainingSample`: the episode reward lands only at the final
completion action position (the last token of the last completion, regardless
of that completion's provenance), ``terminated`` records the explicit
terminal/truncated status mapping, and ``returns``/``old_values`` start as
aligned zero arrays for the Task 3 value pre-pass + GAE write-back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from torchtitan.rl.rollout.types import RolloutTurnID
from torchtitan.rl.trainer.training_sample_builder import TrainingSample

from titaninfra.config import PartialRolloutConfig
from titaninfra.rl.agent.trajectory import require_current_turn, validate_completion_versions
from titaninfra.rl.agent.tree import iter_training_documents
from titaninfra.rl.environments.message import MessageRollout
from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample, ResponseOriginRange
from titaninfra.rl.expert_replay.stitch import stitch_turn_artifacts
from titaninfra.rl.types import (
    BridgeAction,
    Completion,
    Rollout,
    RolloutStatus,
    TokenProvenance,
    TreeRollout,
)

__all__ = [
    "ActorCriticExpertReplayTrainingSample",
    "ActorCriticTrainingSample",
    "TrainingSample",
    "rollout_to_actor_critic_training_sample",
    "rollout_to_training_sample",
]


def rollout_to_training_documents(
    rollout: Rollout, advantage: float, *, group_index: int, rollout_index: int,
    partial_rollout: PartialRolloutConfig | None = None,
    record_response_origins: bool = False,
    collect_block_ids: bool = True,
) -> list[Any]:
    """Project one rollout into independent Batcher documents, one per verified segment."""
    if isinstance(rollout, TreeRollout):
        return _tree_documents(
            rollout, advantage, group_index, rollout_index, partial_rollout or rollout.partial_rollout,
            collect_block_ids=collect_block_ids,
        )
    if not any(
        turn.compaction_event is not None
        or turn.history_rewrite is not None
        or turn.bridge_action is BridgeAction.FULL_RENDER
        for turn in rollout.turns
    ):
        sample = rollout_to_training_sample(
            rollout, advantage, group_index=group_index, rollout_index=rollout_index,
            partial_rollout=partial_rollout, collect_block_ids=collect_block_ids,
            record_response_origins=record_response_origins,
        )
        return [sample]
    _validate_training_versions(rollout, partial_rollout)
    if any(
        turn.completion.routed_experts is not None and turn.compaction_event is not None
        for turn in rollout.turns
    ):
        raise ValueError("R3 with compaction is unsupported")
    documents: list[Any] = []
    for segment_index, segment in enumerate(rollout.segments):
        turns = rollout.turns[segment.turn_start : segment.turn_end]
        first = replace(
            turns[0], bridge_action=None, prompt_prefix_len=None,
            compaction_event=None, history_rewrite=None,
        )
        view = replace(rollout, turns=(first, *turns[1:]))
        sample = _pack_training_sample(
            view, advantage, group_index, rollout_index, collect_block_ids=collect_block_ids
        )
        if record_response_origins and isinstance(sample, ExpertReplayTrainingSample):
            sample = _attach_response_origins(
                sample,
                view,
                turn_index_offset=segment.turn_start,
                segment_index_offset=segment_index,
            )
        documents.append(
            replace(
                sample,
                rollout_id=RolloutTurnID(
                    group_id=group_index, rollout_id=rollout_index, turn_id=segment.turn_start
                ),
            )
        )
    from titaninfra.rl.agent.trajectory import summary_training_samples

    documents.extend(
        summary_training_samples(
            rollout,
            episode_advantage=advantage,
            group_index=group_index,
            rollout_index=rollout_index,
        )
    )
    return documents


def _tree_documents(rollout, advantage, group_index, rollout_index, partial_rollout, *, collect_block_ids):
    from titaninfra.rl.agent.trajectory import summary_training_samples

    if not rollout.status.is_trainable:
        raise ValueError('expected trainable tree rollout')
    tree = rollout.tree
    latest = partial_rollout and partial_rollout.mixed_version_policy == 'latest_only'
    parents = {b.parent_segment_id for b in tree.branches}
    summaries = []
    owned = {t.completion.request_id for t in rollout.turns}
    salts = {t.completion.cache_salt for t in rollout.turns if not t.compaction_event and t.bridge_action is None}
    for branch in tree.branches:
        view = Rollout(rollout.sample_id, rollout.policy_version, rollout.status, branch.turns)
        for t in branch.turns:
            c = t.completion
            validate_completion_versions(c)
            if c.routed_experts is not None:
                raise ValueError('R3 with tree training is unsupported')
            if c.policy_version != rollout.policy_version and (not latest or c.policy_version > rollout.policy_version):
                raise ValueError('mixed policy versions cannot enter training')
            if t.compaction_event:
                if c.cached_tokens or not c.cache_salt or c.cache_salt in salts:
                    raise ValueError('invalid compaction cache boundary')
                salts.add(c.cache_salt)
                receipt = getattr(t.compaction_event, "policy_receipt", None)
                if receipt and receipt.train_summary_tokens:
                    if receipt.completion.request_id in owned:
                        raise ValueError('duplicate summary ownership')
                    owned.add(receipt.completion.request_id)
        if latest and branch.segments[-1].segment_id not in parents:
            require_current_turn(branch.turns[-1].completion, rollout.policy_version)
        summaries.extend(summary_training_samples(
            view, episode_advantage=_validate_advantage(advantage) * branch.weight,
            group_index=group_index, rollout_index=rollout_index,
        ))
    samples = []
    for doc in iter_training_documents(tree):
        view = Rollout(rollout.sample_id, rollout.policy_version, rollout.status, doc.turns)
        sample = _pack_training_sample(
            view, advantage * doc.weight, group_index, rollout_index, collect_block_ids=collect_block_ids
        )
        sample.loss_mask[:] &= doc.loss_mask
        sample.logprobs[~sample.loss_mask] = 0
        sample.advantage[~sample.loss_mask] = 0
        if sample.loss_mask.any():
            samples.append(sample)
    return [replace(s, rollout_id=replace(s.rollout_id, turn_id=i))
            for i, s in enumerate(samples + summaries)]


def rollout_to_training_sample(
    rollout: Rollout,
    advantage: float,
    *,
    group_index: int = 0,
    rollout_index: int = 0,
    partial_rollout: PartialRolloutConfig | None = None,
    collect_block_ids: bool = True,
    record_response_origins: bool = False,
) -> TrainingSample:
    """Pack one trainable ``rollout`` into an upstream ``TrainingSample``.

    ``advantage`` is a finite scalar per sequence (the episode advantage for
    multi-turn rollouts); upstream stores it per-token, so it lands on the
    completion positions with prompt/delta positions at ``0.0``.
    ``group_index``/``rollout_index`` are the caller-supplied deterministic
    sibling indices for the upstream ``RolloutTurnID`` (``turn_id`` is always
    0 — the continuous segment starts at turn 0).

    The controller excludes whole truncated trajectories before training.
    This lower-level bridge checks ``RolloutStatus.is_trainable`` and can
    still pack length or turn cutoffs for inspection. Infrastructure errors,
    unknown outcomes and an overlong first prompt never produce samples.
    An empty rollout, a turn missing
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
    appended. Only current-version ``BEHAVIOR`` completions receive logprobs,
    advantage and loss. ``latest_only`` requires the final turn to be current
    and masks older completions as context. Routed-experts artifacts
    are all-or-none per turn: a chain with no captures keeps the plain
    upstream ``TrainingSample`` class-for-class; a chain with a capture on
    EVERY turn yields the :class:`ExpertReplayTrainingSample` subclass whose
    ``routed_experts`` is the Task 5 continuous stitch of the per-turn
    artifacts (``L - 1`` rows over the same continuous stream). This slice
    rejects loudly: a later turn that is not EXTEND (or lacks
    ``prompt_prefix_len``), a prefix length/token mismatch against the
    accumulated sequence, a version outside the admission policy, a mixed
    per-turn artifact presence (naming the missing turns), or per-turn
    artifacts whose shapes/dtypes disagree with each other.
    """
    if isinstance(rollout, TreeRollout):
        raise ValueError('tree training requires rollout_to_training_documents')
    _validate_training_versions(rollout, partial_rollout)
    sample = _pack_training_sample(
        rollout, advantage, group_index, rollout_index, collect_block_ids=collect_block_ids
    )
    if record_response_origins and isinstance(sample, ExpertReplayTrainingSample):
        sample = _attach_response_origins(sample, rollout)
    return sample


def _attach_response_origins(
    sample: ExpertReplayTrainingSample,
    rollout: Rollout,
    *,
    turn_index_offset: int = 0,
    segment_index_offset: int = 0,
) -> ExpertReplayTrainingSample:
    """Attach request-owned label ranges only when parity explicitly asks for them."""
    segment_by_turn = {
        turn_index + turn_index_offset: segment_index + segment_index_offset
        for segment_index, segment in enumerate(rollout.segments)
        for turn_index in range(segment.turn_start, segment.turn_end)
    }
    ranges: list[ResponseOriginRange] = []
    sequence_length = 0
    for turn_index, turn in enumerate(rollout.turns):
        prompt_ids = turn.prompt_token_ids
        prompt_prefix_len = 0 if turn_index == 0 else turn.prompt_prefix_len
        if prompt_prefix_len is None:
            raise ValueError("response origin requires a verified EXTEND prompt prefix")
        prompt_part_length = len(prompt_ids) - prompt_prefix_len
        sequence_length += prompt_part_length
        completion = turn.completion
        request_id = completion.request_id
        if (
            _trains(completion, rollout.policy_version)
            and isinstance(request_id, str)
            and request_id
            and completion.num_behavior_calls in (None, 1)
            and all(source == request_id for source in (completion.behavior_request_ids or ()))
        ):
            start = sequence_length - 1
            stop = start + len(completion.token_ids)
            if not 0 <= start < stop <= sample.token_ids.size - 1:
                raise ValueError("response origin does not identify a packed label interval")
            ranges.append(
                ResponseOriginRange(
                    request_id=request_id,
                    start=start,
                    stop=stop,
                    turn_index=turn_index + turn_index_offset,
                    segment_index=segment_by_turn[turn_index + turn_index_offset],
                    behavior_version=completion.policy_version,
                )
            )
        sequence_length += len(completion.token_ids)
    legacy_origin = (ranges[0].request_id, ranges[0].start) if len(ranges) == 1 else None
    return replace(sample, response_origins=tuple(ranges), response_origin=legacy_origin)


@dataclass(kw_only=True, slots=True)
class WeightedTrainingSample(TrainingSample):
    loss_weight: np.ndarray | None
    block_ids: np.ndarray | None = None


def _message_weight(completion: Completion, *, resolved=False) -> float:
    from collections.abc import Mapping

    from titaninfra.config.message_mask import block_multiplier

    message = completion.message
    if message.get("role", "assistant") != "assistant":
        raise ValueError("only assistant actions can receive policy gradients")
    weight = message.get("weight", 1.0)
    if type(weight) not in (int, float) or not 0 <= weight <= 1:
        raise ValueError("assistant message.weight must be a finite number in [0, 1]")
    for source in (message, message.get("loss_config"), message.get("loss")):
        if isinstance(source, Mapping) and (
            source.get("thinking_scale", 1) != 1
            or any(v != 1 for v in (source.get("type_overrides") or {}).values())
        ):
            raise ValueError("thinking/type weights require sampled token spans")
    for key in ("blocks", "content"):
        blocks = message.get(key)
        if isinstance(blocks, (list, tuple)):
            for block in blocks:
                scale = block.get("weight") if isinstance(block, Mapping) else getattr(block, "weight", None)
                tag = block.get("type") if isinstance(block, Mapping) else type(block).__name__
                if tag in ("tool_result", "ToolResultBlock", "image", "ImageBlock",
                           "history_summary", "HistorySummaryBlock"):
                    raise ValueError("external blocks cannot receive policy gradients")
                if block_multiplier(tag, scale) != 1 and not resolved:
                    raise ValueError("block weight requires sampled token spans")
    return float(weight)


def _supervise(sample: TrainingSample, rollout: Rollout, *, collect_block_ids: bool) -> TrainingSample:
    # The metric-only tags are independent of the policy weights and loss mask.
    weights = [_message_weight(turn.completion, resolved=bool(turn.token_scales)) for turn in rollout.turns]
    ids = None
    if collect_block_ids and not isinstance(sample, ExpertReplayTrainingSample) and any(
        t.block_spans for t in rollout.turns
    ):
        from titaninfra.rl.diagnostics.blocks import KINDS

        ids = np.zeros(len(sample.token_ids), dtype=np.uint8)
        for t in rollout.turns:
            start = len(t.prompt_token_ids)
            for lo, hi, tag in t.block_spans:
                ids[start + lo:start + hi] = KINDS.index(tag)
    if all(w == 1 for w in weights) and not any(turn.token_scales for turn in rollout.turns):
        if ids is None:
            return sample
        from dataclasses import fields

        return WeightedTrainingSample(**{f.name: getattr(sample, f.name) for f in fields(sample)},
                                      loss_weight=None, block_ids=ids)
    if isinstance(sample, ExpertReplayTrainingSample):
        raise ValueError("message weights require the text policy batcher without expert replay")
    from dataclasses import fields

    scales = np.zeros_like(sample.advantage, dtype=np.float32)
    for turn, weight in zip(rollout.turns, weights, strict=True):
        start = len(turn.prompt_token_ids)
        scales[start : start + len(turn.completion.token_ids)] = np.asarray(turn.token_scales or 1.0) * weight
    scales[~sample.loss_mask] = 0
    sample.loss_mask[:] &= scales > 0
    return WeightedTrainingSample(
        **{f.name: getattr(sample, f.name) for f in fields(sample)}, loss_weight=scales, block_ids=ids
    )


def _pack_training_sample(
    rollout: Rollout, advantage: float, group_index: int, rollout_index: int, *, collect_block_ids: bool
) -> TrainingSample:
    sample = _pack_unweighted_sample(rollout, advantage, group_index, rollout_index)
    return _supervise(sample, rollout, collect_block_ids=collect_block_ids)


def _pack_unweighted_sample(
    rollout: Rollout, advantage: float, group_index: int, rollout_index: int
) -> TrainingSample:
    """Pack a verified trajectory or one of its independent segments."""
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
    trains = _trains(completion, rollout.policy_version)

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
        min_policy_version=rollout.policy_version,
        max_policy_version=rollout.policy_version,
        token_ids=token_ids,
        loss_mask=loss_mask,
        logprobs=logprobs,
        advantage=advantage_array,
        images=(),
        image_placeholders=(),
    )
    _attach_images(sample_kwargs, rollout)
    if completion.routed_experts is not None:
        sample_kwargs["routed_experts"] = completion.routed_experts.to_numpy()
        return ExpertReplayTrainingSample(**sample_kwargs)
    return TrainingSample(**sample_kwargs)


def _attach_images(sample_kwargs, rollout: Rollout) -> None:
    if not any(turn.images for turn in rollout.turns):
        return
    import base64
    import hashlib

    from renderers import PlaceholderRange
    from torchtitan.rl.rollout.types import PromptImage

    from titaninfra.rl.vision import SPECS, placeholder_ranges

    previous = ()
    for turn in rollout.turns:
        if turn.images[:len(previous)] != previous:
            raise ValueError('image prefix changed during training')
        if turn.images:
            families = {image.family for image in turn.images}
            if len(families) != 1:
                raise ValueError('mixed image families')
            token = SPECS[next(iter(families))].token
            if token in turn.completion.token_ids:
                raise ValueError('sampled image placeholder cannot be trained')
        ranges = placeholder_ranges(turn.prompt_token_ids, turn.images)
        previous = turn.images
    images = []
    for image in previous:
        data = base64.b64decode(image.png, validate=True)
        if hashlib.sha256(data).hexdigest() != image.digest:
            raise ValueError('image digest mismatch')
        images.append(PromptImage(hash_value=image.digest, source_path='inline', grid_thw=image.grid_thw, data=data))
    sample_kwargs['images'] = tuple(images)
    sample_kwargs['image_placeholders'] = tuple(
        PlaceholderRange(offset=offset, length=length) for offset, length in ranges
    )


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
    is appended. Only verified current-version behavior tokens train;
    the sample version range describes those targets.

    Routed-experts artifacts are resolved all-or-none up front — after the
    structural Completion-record check (a corrupt non-Completion turn is a
    structural error, never a "missing artifact") and before any other
    structural work: a chain with no
    captures returns the plain upstream ``TrainingSample`` exactly as before;
    a chain with a capture on every turn stitches the per-turn artifacts into
    ONE continuous ``(L - 1, num_layers, top_k)`` routing array (the expected
    topology is read from turn 0's recorded artifact shape — the stitch
    re-validates every turn against it and the Batcher pins it against the
    configured ``ExpertReplayConfig``) and returns the
    :class:`ExpertReplayTrainingSample` subclass with every other field
    identical to the plain twin. A mixed chain raises ``ValueError`` naming
    the missing turns. Any other violation — non-EXTEND later turn, missing
    ``prompt_prefix_len``, prefix length/token mismatch, policy-version
    divergence — raises ``ValueError`` before a sample exists.
    """
    advantage_value = _validate_advantage(advantage)

    # Structural record checks come BEFORE the presence resolution: a
    # non-Completion turn is a corrupt record, never a "missing artifact".
    for index, turn in enumerate(rollout.turns):
        if not isinstance(turn.completion, Completion):
            raise ValueError(
                f"turn {index} completion must be a Completion, "
                f"got {type(turn.completion).__name__}"
            )
    artifacts = [turn.completion.routed_experts for turn in rollout.turns]
    missing = [index for index, artifact in enumerate(artifacts) if artifact is None]
    if missing and len(missing) != len(rollout.turns):
        raise ValueError(
            "routed_experts artifacts are all-or-none per turn; turn(s) "
            f"{missing} carry none"
        )

    spans: list[tuple[tuple[int, ...], Completion]] = []
    accumulated: list[int] = []
    for index, turn in enumerate(rollout.turns):
        completion = turn.completion
        if not turn.prompt_token_ids:
            raise ValueError(
                f"turn {index} is missing prompt_token_ids: the rollout service "
                "must pass the renderer's actual prompt ids (text "
                "re-tokenization is not allowed)"
            )
        _validate_completion(completion)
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
        if _trains(completion, rollout.policy_version):
            loss_mask[position : position + num_completion] = True
            logprobs[position : position + num_completion] = np.asarray(
                completion.behavior_logprobs, dtype=np.float32
            )
            advantage_array[position : position + num_completion] = advantage_value
        position += num_completion

    sample_kwargs: dict[str, Any] = dict(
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
    _attach_images(sample_kwargs, rollout)
    if not missing:
        # Every turn carries a capture: stitch the per-turn artifacts into
        # the one continuous routing array (L - 1 rows over the identical
        # stream). The expected topology comes from turn 0's recorded shape;
        # the stitch re-validates every turn against it.
        num_layers, top_k = artifacts[0].shape[1], artifacts[0].shape[2]
        sample_kwargs["routed_experts"] = stitch_turn_artifacts(
            rollout.turns, num_layers=num_layers, top_k=top_k
        )
        return ExpertReplayTrainingSample(**sample_kwargs)
    return TrainingSample(**sample_kwargs)


def _trains(completion: Completion, policy_version: int) -> bool:
    """Verified spans all agree with the completion's declared version."""
    return completion.provenance is TokenProvenance.BEHAVIOR and completion.policy_version == policy_version


def _validate_training_versions(
    rollout: Rollout, partial_rollout: PartialRolloutConfig | None = None,
) -> None:
    if partial_rollout is None and isinstance(rollout, MessageRollout):
        partial_rollout = rollout.partial_rollout
    latest_only = partial_rollout is not None and partial_rollout.mixed_version_policy == "latest_only"
    for turn in rollout.turns:
        completion = turn.completion
        if not isinstance(completion, Completion):
            raise ValueError(
                f"turn completion must be a Completion, got {type(completion).__name__}"
            )
        validate_completion_versions(completion)
        if latest_only and completion.policy_version < rollout.policy_version:
            continue
        if completion.policy_version != rollout.policy_version:
            raise ValueError(
                f"turn completion policy_version {completion.policy_version} differs from "
                f"rollout policy_version {rollout.policy_version}: mixed policy versions cannot enter training"
            )
    if latest_only and rollout.turns:
        require_current_turn(rollout.turns[-1].completion, rollout.policy_version)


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


# Rollout statuses whose episodes were cut short by a budget rather than
# ending: the final position bootstraps from its own visible value (GAE
# terminated=False) instead of a zero terminal next value. Every other
# trainable status (completed, parse/policy/timeout failures) is terminal.
_TRUNCATED_STATUSES = frozenset(
    {
        RolloutStatus.TRUNCATED_MAX_LENGTH,
        RolloutStatus.TRUNCATED_MAX_TURNS,
    }
)


@dataclass(kw_only=True, slots=True)
class ActorCriticTrainingSample(TrainingSample):
    """Upstream ``TrainingSample`` plus the actor-critic value fields.

    ``rewards`` is the per-token reward stream (the episode reward at the
    final completion action position, ``0.0`` elsewhere), ``terminated`` the
    explicit terminal/truncated episode flag, and ``returns``/``old_values``
    the GAE targets — aligned zero arrays until the Task 3 value pre-pass
    writes the real GAE outputs back. All four default to ``None`` so the
    record stays source-compatible with the upstream dataclass (the fields
    trail every inherited one); the actor-critic Batcher rejects incomplete
    samples loudly instead of packing fabricated zeros.
    """

    rewards: np.ndarray | None = None
    terminated: bool | None = None
    returns: np.ndarray | None = None
    old_values: np.ndarray | None = None


@dataclass(kw_only=True, slots=True)
class ActorCriticExpertReplayTrainingSample(ExpertReplayTrainingSample):
    """Captured/stitched routing rows plus the actor-critic value fields.

    The combined actor-critic x R3 sample (Task 5): an
    :class:`ExpertReplayTrainingSample` (single-turn capture or the
    continuous multi-turn stitch) that ALSO carries the
    :class:`ActorCriticTrainingSample` value fields for the value pre-pass
    and GAE write-back — ``rewards``/``terminated``/``returns``/
    ``old_values`` with the same ``None`` defaults and semantics. The value
    fields are re-declared rather than inherited because both single-purpose
    samples are ``slots=True`` siblings: a multiple-inheritance diamond has
    no consistent instance layout, so the combined record extends the
    expert-replay sample in a single chain and the actor-critic Batcher
    admits it explicitly. A hand-built record missing either field set is
    rejected loudly by the combined Batcher instead of training on
    fabricated zeros or native routing.
    """

    rewards: np.ndarray | None = None
    terminated: bool | None = None
    returns: np.ndarray | None = None
    old_values: np.ndarray | None = None


def rollout_to_actor_critic_training_sample(
    rollout: Rollout,
    *,
    group_index: int = 0,
    rollout_index: int = 0,
) -> ActorCriticTrainingSample:
    """Pack one trainable ``rollout`` into an actor-critic ``TrainingSample``.

    The token layout, loss mask, behavior logprobs, policy versions and
    ``RolloutTurnID`` are byte-identical to the critic-free bridge: the same
    :func:`rollout_to_training_sample` packing runs with a ``0.0`` scalar
    advantage placeholder (the per-token GAE advantages land in the Task 3
    write-back, so ``advantage`` is all zeros here). On top of that skeleton:

    * ``rewards`` carries the episode reward at the final completion action
      position — the last token of the last completion, whether or not that
      completion trains — and ``0.0`` everywhere else;
    * ``terminated`` is False exactly for the length/max-turn truncations
      (which bootstrap from the last visible value) and True for every other
      trainable status;
    * ``returns``/``old_values`` are aligned zero arrays awaiting the GAE
      write-back.

    A rollout without an episode reward, or with a non-finite one, raises
    ``ValueError`` — GAE cannot run without the reward. Routed-experts
    captures follow the critic-free bridge exactly (single-turn capture or
    all-or-none per-turn multi-turn captures): a rollout carrying them yields
    the combined :class:`ActorCriticExpertReplayTrainingSample` whose value
    pre-pass and training forward replay the identical routing rows, while a
    rollout without them keeps the plain :class:`ActorCriticTrainingSample`.
    """
    if any(turn.token_scales or _message_weight(turn.completion) != 1 for turn in rollout.turns):
        raise ValueError("GAE requires independent temporal and critic masks for message weights")
    base = rollout_to_training_sample(
        rollout, 0.0, group_index=group_index, rollout_index=rollout_index, collect_block_ids=False
    )
    if rollout.reward is None:
        raise ValueError(
            "rollout_to_actor_critic_training_sample requires an episode reward; "
            f"rollout {rollout.sample_id!r} has none"
        )
    reward = rollout.reward.reward
    if not math.isfinite(reward):
        raise ValueError(f"episode reward must be finite, got {reward!r}")

    length = base.token_ids.size
    rewards = np.zeros(length, dtype=np.float32)
    # The stream always ends with the last turn's completion, so the final
    # position is the final completion action — the episode reward's only slot.
    rewards[length - 1] = reward
    sample_cls: type[ActorCriticTrainingSample] | type[ActorCriticExpertReplayTrainingSample]
    sample_cls = ActorCriticTrainingSample
    extra: dict[str, Any] = {}
    if isinstance(base, ExpertReplayTrainingSample):
        sample_cls = ActorCriticExpertReplayTrainingSample
        extra["routed_experts"] = base.routed_experts
    return sample_cls(
        rollout_id=base.rollout_id,
        min_policy_version=base.min_policy_version,
        max_policy_version=base.max_policy_version,
        token_ids=base.token_ids,
        loss_mask=base.loss_mask,
        logprobs=base.logprobs,
        advantage=base.advantage,
        images=base.images,
        image_placeholders=base.image_placeholders,
        rewards=rewards,
        terminated=rollout.status not in _TRUNCATED_STATUSES,
        returns=np.zeros(length, dtype=np.float32),
        old_values=np.zeros(length, dtype=np.float32),
        **extra,
    )
