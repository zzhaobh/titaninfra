"""RED-phase contract for actor-critic samples and the value-field Batcher.

Expected production surface:

* ``titaninfra.rl.training.ActorCriticTrainingSample`` — the REAL upstream
  ``torchtitan.rl.trainer.training_sample_builder.TrainingSample`` with four
  added fields: ``rewards``/``returns``/``old_values`` (per-token float32
  arrays aligned with ``token_ids``) and ``terminated`` (episode terminal vs
  truncated). All four default to ``None`` so hand-built records stay
  source-compatible; the Batcher rejects incomplete samples loudly.
* ``titaninfra.rl.training.rollout_to_actor_critic_training_sample(rollout,
  *, group_index=0, rollout_index=0)`` — the actor-critic bridge. Token ids,
  loss mask, behavior logprobs, policy versions and identity are BYTE-IDENTICAL
  to the existing critic-free bridge (the same packing code runs with a 0.0
  scalar advantage placeholder; the GAE write-back lands in Task 3). The
  episode reward lands ONLY at the final completion action position (the last
  token of the last completion); every other position carries 0.0.
  ``terminated`` is True for completed/policy-side-failure episodes and False
  for length/max-turn truncations (which bootstrap). ``returns``/``old_values``
  start as aligned zero arrays. A missing/non-finite reward or a
  non-trainable status raises ``ValueError``. Task 5 adds the combined
  actor-critic x R3 sample: a completion carrying a routed-experts capture
  (single-turn, or every turn of a multi-turn EXTEND chain) yields
  ``ActorCriticExpertReplayTrainingSample`` with the captured/stitched
  routing rows on top of the same value fields; mixed per-turn presence
  raises.
* ``titaninfra.rl.services.actor_critic.batcher.ActorCriticBatcher`` — upstream
  ``Batcher`` subclass whose ``_pack_training_samples`` calls ``super()`` first
  and packs ``rewards``/``returns``/``old_values`` in EXACTLY the upstream
  order: per-sample ``field[1:]`` (the same shift as ``advantages``), 0.0
  padding up to ``per_sample_pad_multiple``, 0.0 tail to the microbatch token
  count. It also emits ``sample_spans`` — one frozen
  ``ActorCriticSampleSpan(start, num_tokens, terminated)`` per sample, ``start``
  advancing by PADDED rows — and returns an ``ActorCriticTrainingMicrobatch``
  whose ``as_input_dict`` adds ``returns``/``old_values`` to ``loss_kwargs``
  (rewards/spans stay microbatch fields for the Task 3 GAE write-back). A plain
  ``TrainingSample``, a missing field, a length misaligned with ``token_ids``
  or a non-finite value raises ``ValueError`` — never a silent zero-fill.

Local-environment note: the upstream torchtitan import chain is not installed
on the editing host; these tests run on a CUDA dev node.
"""

import numpy as np
import pytest
import torch
from torchtitan.rl.rollout.types import RolloutTurnID
from torchtitan.rl.trainer.training_sample_builder import TrainingSample

from titaninfra.rl.training import (
    ActorCriticTrainingSample,
    rollout_to_actor_critic_training_sample,
    rollout_to_training_sample,
)
from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutStatus,
    RubricOutput,
    TokenProvenance,
    Turn,
)

_PROMPT_TOKEN_IDS = (10, 11)
_COMPLETION_TOKEN_IDS = (12, 13)
_BEHAVIOR_LOGPROBS = (-0.2, -0.3)
_REWARD = 0.75


def _completion(**overrides) -> Completion:
    kwargs = dict(
        token_ids=_COMPLETION_TOKEN_IDS,
        behavior_logprobs=_BEHAVIOR_LOGPROBS,
        finish_reason="stop",
        policy_version=3,
        request_id="r1",
        message={"role": "assistant", "content": "4"},
    )
    kwargs.update(overrides)
    return Completion(**kwargs)


def _rollout(completion: Completion | None = None, **overrides) -> Rollout:
    kwargs = dict(
        sample_id="s1",
        policy_version=3,
        status=RolloutStatus.COMPLETED,
        reward=RubricOutput(reward=_REWARD),
        turns=(Turn(completion=completion or _completion(), prompt_token_ids=_PROMPT_TOKEN_IDS),),
    )
    kwargs.update(overrides)
    return Rollout(**kwargs)


def _extend_turn(
    token_ids=(16, 17),
    behavior_logprobs=(-0.4, -0.5),
    request_id="r2",
    policy_version=3,
    prompt_token_ids=(10, 11, 12, 13, 14, 15),
    prompt_prefix_len=4,
    bridge_action="extend",
    routed_experts=None,
) -> Turn:
    return Turn(
        completion=_completion(
            token_ids=token_ids,
            behavior_logprobs=behavior_logprobs,
            request_id=request_id,
            policy_version=policy_version,
            routed_experts=routed_experts,
        ),
        prompt_token_ids=prompt_token_ids,
        prompt_prefix_len=prompt_prefix_len,
        bridge_action=bridge_action,
    )


def _extend_rollout(**turn_overrides) -> Rollout:
    """Two-turn EXTEND chain: P0=(10,11) C0=(12,13), then env delta (14,15)
    whose prefix_len=4 prefix is the accumulated sequence, plus C1=(16,17)."""
    return _rollout(turns=(_rollout().turns[0], _extend_turn(**turn_overrides)))


def _three_turn_rollout(**overrides) -> Rollout:
    turns = (
        _rollout().turns[0],
        _extend_turn(),
        _extend_turn(
            token_ids=(20, 21),
            behavior_logprobs=(-0.6, -0.7),
            request_id="r3",
            prompt_token_ids=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19),
            prompt_prefix_len=8,
        ),
    )
    return _rollout(turns=turns, **overrides)


def _artifact(payload: np.ndarray):
    """Encode a routing array through the real Task 1 wire decoder."""
    import base64
    import io

    from titaninfra.rl.expert_replay import ExpertReplayConfig, decode_routed_experts

    buffer = io.BytesIO()
    np.save(buffer, payload)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return decode_routed_experts(
        encoded, rows=payload.shape[0], spec=ExpertReplayConfig(enabled=True)
    )


# ---------------------------------------------------------------------------
# Bridge: actor-critic sample fields
# ---------------------------------------------------------------------------


def test_bridge_returns_the_actor_critic_sample_subclass():
    sample = rollout_to_actor_critic_training_sample(_rollout())
    assert isinstance(sample, ActorCriticTrainingSample)
    assert isinstance(sample, TrainingSample)


def test_bridge_token_fields_are_identical_to_the_critic_free_bridge():
    rollout = _rollout()
    base = rollout_to_training_sample(rollout, 0.0, group_index=7, rollout_index=2)
    sample = rollout_to_actor_critic_training_sample(rollout, group_index=7, rollout_index=2)

    assert sample.rollout_id == base.rollout_id == RolloutTurnID(group_id=7, rollout_id=2, turn_id=0)
    assert sample.min_policy_version == base.min_policy_version == 3
    assert sample.max_policy_version == base.max_policy_version == 3
    assert sample.images == base.images == ()
    assert sample.image_placeholders == base.image_placeholders == ()
    for field in ("token_ids", "loss_mask", "logprobs", "advantage"):
        np.testing.assert_array_equal(getattr(sample, field), getattr(base, field))
    # The placeholder advantage is exactly zero everywhere (GAE write-back is Task 3).
    assert not sample.advantage.any()


def test_bridge_token_mask_logprobs_match_the_old_bridge_with_nonzero_advantage():
    """The actor-critic packing is the old bridge's packing: fields that do not
    depend on the scalar advantage are identical for any advantage value."""
    rollout = _extend_rollout()
    old = rollout_to_training_sample(rollout, 1.0)
    sample = rollout_to_actor_critic_training_sample(rollout)
    for field in ("token_ids", "loss_mask", "logprobs"):
        np.testing.assert_array_equal(getattr(sample, field), getattr(old, field))


def test_episode_reward_lands_only_on_the_final_completion_action():
    sample = rollout_to_actor_critic_training_sample(_rollout())
    assert sample.rewards.dtype == np.float32
    assert sample.rewards.shape == (4,)
    np.testing.assert_array_equal(sample.rewards, np.array([0.0, 0.0, 0.0, _REWARD], dtype=np.float32))


def test_multi_turn_reward_lands_only_at_the_last_turns_final_token():
    sample = rollout_to_actor_critic_training_sample(_three_turn_rollout())
    # Stream: P0(10,11) C0(12,13) D1(14,15) C1(16,17) D2(18,19) C2(20,21); L=12.
    assert sample.rewards.shape == (12,)
    expected = np.zeros(12, dtype=np.float32)
    expected[11] = _REWARD
    np.testing.assert_array_equal(sample.rewards, expected)
    # Earlier completion-final positions carry no reward.
    assert sample.rewards[3] == 0.0 and sample.rewards[7] == 0.0


@pytest.mark.parametrize(
    "status, terminated",
    (
        (RolloutStatus.COMPLETED, True),
        (RolloutStatus.ERROR_PARSE, True),
        (RolloutStatus.ERROR_POLICY, True),
        (RolloutStatus.ERROR_TIMEOUT, True),
        (RolloutStatus.TRUNCATED_MAX_LENGTH, False),
        (RolloutStatus.TRUNCATED_MAX_TURNS, False),
    ),
)
def test_terminated_mapping_is_explicit_per_status(status, terminated):
    sample = rollout_to_actor_critic_training_sample(_rollout(status=status))
    assert sample.terminated is terminated


def test_returns_and_old_values_start_as_aligned_zero_arrays():
    sample = rollout_to_actor_critic_training_sample(_rollout())
    for name in ("returns", "old_values"):
        field = getattr(sample, name)
        assert field.dtype == np.float32
        assert field.shape == sample.token_ids.shape
        assert not field.any()


def test_rendered_final_completion_keeps_reward_position_and_zero_mask():
    completion = _completion(provenance=TokenProvenance.RENDERED)
    sample = rollout_to_actor_critic_training_sample(_rollout(completion=completion))
    assert not sample.loss_mask.any()
    assert not sample.logprobs.any()
    np.testing.assert_array_equal(sample.rewards, np.array([0.0, 0.0, 0.0, _REWARD], dtype=np.float32))
    assert sample.terminated is True


def test_missing_reward_raises():
    with pytest.raises(ValueError, match="reward"):
        rollout_to_actor_critic_training_sample(_rollout(reward=None))


def test_non_finite_reward_raises():
    reward = RubricOutput(reward=1.0)
    object.__setattr__(reward, "reward", float("nan"))  # forged foreign record
    with pytest.raises(ValueError, match="finite"):
        rollout_to_actor_critic_training_sample(_rollout(reward=reward))


def test_non_trainable_status_raises():
    with pytest.raises(ValueError, match="trainable"):
        rollout_to_actor_critic_training_sample(_rollout(status=RolloutStatus.ERROR_INFRA))


def test_single_turn_artifact_yields_the_combined_actor_critic_replay_sample():
    """Actor-critic x R3 (Task 5): a completion carrying a capture yields the
    combined sample — the actor-critic value fields AND the routing rows."""
    from titaninfra.rl.training import ActorCriticExpertReplayTrainingSample

    payload = np.arange(4 * 27 * 6, dtype=np.uint8).reshape(4, 27, 6) % 64
    completion = _completion(
        token_ids=(12, 13, 14),
        behavior_logprobs=(-0.2, -0.3, -0.4),
        routed_experts=_artifact(payload),
    )
    sample = rollout_to_actor_critic_training_sample(_rollout(completion=completion))

    assert isinstance(sample, ActorCriticExpertReplayTrainingSample)
    # The combined record extends the expert-replay sample in one slots-safe
    # chain and re-declares the actor-critic value fields (a slots diamond
    # has no consistent layout).
    from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample

    assert isinstance(sample, ExpertReplayTrainingSample)
    np.testing.assert_array_equal(sample.routed_experts, payload)
    assert sample.routed_experts.flags.c_contiguous
    assert not sample.routed_experts.flags.writeable
    # The value fields follow the critic-free actor-critic contract exactly.
    assert sample.rewards.tolist() == [0.0, 0.0, 0.0, 0.0, _REWARD]
    assert sample.terminated is True
    np.testing.assert_array_equal(sample.returns, np.zeros(5, dtype=np.float32))
    np.testing.assert_array_equal(sample.old_values, np.zeros(5, dtype=np.float32))
    np.testing.assert_array_equal(sample.advantage, np.zeros(5, dtype=np.float32))


def test_multi_turn_artifacts_yield_the_combined_sample_with_stitched_rows():
    """Every turn carrying a capture: the combined sample's routing rows are
    the continuous stitch and the value fields land on the continuous stream."""
    from titaninfra.rl.training import ActorCriticExpertReplayTrainingSample

    turn0_payload = np.arange(3 * 27 * 6, dtype=np.uint8).reshape(3, 27, 6) % 64
    turn1_payload = (np.arange(7 * 27 * 6, dtype=np.uint8).reshape(7, 27, 6) + 1) % 64
    turns = (
        Turn(
            completion=_completion(routed_experts=_artifact(turn0_payload)),
            prompt_token_ids=(10, 11),
        ),
        _extend_turn(routed_experts=_artifact(turn1_payload)),
    )
    sample = rollout_to_actor_critic_training_sample(_rollout(turns=turns))

    assert isinstance(sample, ActorCriticExpertReplayTrainingSample)
    assert sample.token_ids.tolist() == [10, 11, 12, 13, 14, 15, 16, 17]
    expected = np.concatenate([turn0_payload, turn1_payload[3:]], axis=0)
    np.testing.assert_array_equal(sample.routed_experts, expected)
    # The episode reward lands only at the final completion action position.
    assert sample.rewards.tolist() == [0.0] * 7 + [_REWARD]
    assert sample.terminated is True


def test_multi_turn_mixed_artifact_presence_raises_in_the_actor_critic_bridge():
    artifact = _artifact(np.zeros((7, 27, 6), dtype=np.uint8))
    turns = (
        _rollout().turns[0],  # no artifact
        _extend_turn(routed_experts=artifact),
    )
    with pytest.raises(ValueError, match="all-or-none"):
        rollout_to_actor_critic_training_sample(_rollout(turns=turns))


def test_multi_turn_without_artifacts_keeps_the_plain_actor_critic_sample():
    sample = rollout_to_actor_critic_training_sample(_extend_rollout())

    assert type(sample) is ActorCriticTrainingSample
    assert not hasattr(sample, "routed_experts")


def test_hand_built_sample_defaults_keep_new_fields_none():
    sample = ActorCriticTrainingSample(
        min_policy_version=0,
        max_policy_version=0,
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        token_ids=np.arange(4, dtype=np.int64),
        loss_mask=np.zeros(4, dtype=bool),
        logprobs=np.zeros(4, dtype=np.float32),
        advantage=np.zeros(4, dtype=np.float32),
    )
    assert sample.rewards is None
    assert sample.terminated is None
    assert sample.returns is None
    assert sample.old_values is None


# ---------------------------------------------------------------------------
# Batcher: aligned value fields and exact per-sample spans
# ---------------------------------------------------------------------------


def _ac_sample(
    length: int,
    *,
    rewards=None,
    returns=None,
    old_values=None,
    terminated=True,
    group_id: int = 0,
    rollout_id: int = 0,
) -> ActorCriticTrainingSample:
    """One hand-built actor-critic sample with distinct per-position values."""
    if rewards is None:
        rewards = np.full(length, 0.25 * (rollout_id + 1), dtype=np.float32)
    if returns is None:
        returns = np.arange(length, dtype=np.float32) + 10.0 * (rollout_id + 1)
    if old_values is None:
        old_values = np.arange(length, dtype=np.float32) - 5.0 * (rollout_id + 1)
    return ActorCriticTrainingSample(
        min_policy_version=0,
        max_policy_version=0,
        rollout_id=RolloutTurnID(group_id=group_id, rollout_id=rollout_id, turn_id=0),
        token_ids=np.arange(length, dtype=np.int64),
        loss_mask=np.zeros(length, dtype=bool),
        logprobs=np.zeros(length, dtype=np.float32),
        advantage=np.full(length, 0.5, dtype=np.float32),
        rewards=rewards,
        terminated=terminated,
        returns=returns,
        old_values=old_values,
    )


def _batcher(*, num_tokens: int = 16, per_sample_pad_multiple: int = 1):
    from titaninfra.rl.services.actor_critic.batcher import ActorCriticBatcher

    return ActorCriticBatcher.Config(
        rdma_min_tensor_bytes=None,
        per_sample_pad_multiple=per_sample_pad_multiple,
    ).build(
        num_tokens_per_microbatch_per_dp_rank=num_tokens,
        max_context_length=num_tokens,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0, replays_kept_sets=False,
    )


def test_batcher_packs_value_fields_shifted_like_advantages():
    from titaninfra.rl.services.actor_critic.batcher import (
        ActorCriticSampleSpan,
        ActorCriticTrainingMicrobatch,
    )

    sample_a = _ac_sample(5, rollout_id=0, terminated=True)
    sample_b = _ac_sample(4, rollout_id=1, terminated=False)

    microbatch = _batcher()._pack_training_samples([sample_a, sample_b])

    assert isinstance(microbatch, ActorCriticTrainingMicrobatch)
    assert microbatch.input.numel() == 16
    # Real rows per sample are token_ids.size - 1 (the upstream shift).
    for name in ("rewards", "returns", "old_values"):
        packed = getattr(microbatch, name)
        assert packed.dtype == torch.float32
        assert packed.shape == (16,)
        np.testing.assert_array_equal(packed[0:4].numpy(), getattr(sample_a, name)[1:])
        np.testing.assert_array_equal(packed[4:7].numpy(), getattr(sample_b, name)[1:])
        assert (packed[7:] == 0.0).all()
    # The value fields follow EXACTLY the upstream advantage shift.
    np.testing.assert_array_equal(microbatch.advantages[0:4].numpy(), sample_a.advantage[1:])
    np.testing.assert_array_equal(microbatch.advantages[4:7].numpy(), sample_b.advantage[1:])
    # Exact per-sample spans, terminated flags included.
    assert microbatch.sample_spans == (
        ActorCriticSampleSpan(start=0, num_tokens=4, terminated=True),
        ActorCriticSampleSpan(start=4, num_tokens=3, terminated=False),
    )


def test_batcher_spans_advance_by_padded_rows():
    sample_a = _ac_sample(4, rollout_id=0)  # 3 real rows, padded to 4
    sample_b = _ac_sample(3, rollout_id=1)  # 2 real rows

    microbatch = _batcher(per_sample_pad_multiple=4)._pack_training_samples([sample_a, sample_b])

    (span_a, span_b) = microbatch.sample_spans
    assert (span_a.start, span_a.num_tokens) == (0, 3)
    assert (span_b.start, span_b.num_tokens) == (4, 2)
    np.testing.assert_array_equal(microbatch.returns[4:6].numpy(), sample_b.returns[1:])
    # Sample A's per-sample padding row and the tail stay zero-filled.
    assert microbatch.returns[3] == 0.0
    assert (microbatch.returns[6:] == 0.0).all()


def test_batcher_rejects_a_plain_training_sample():
    plain = TrainingSample(
        min_policy_version=0,
        max_policy_version=0,
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        token_ids=np.arange(4, dtype=np.int64),
        loss_mask=np.zeros(4, dtype=bool),
        logprobs=np.zeros(4, dtype=np.float32),
        advantage=np.zeros(4, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="ActorCriticTrainingSample"):
        _batcher()._pack_training_samples([plain])


@pytest.mark.parametrize("missing", ("rewards", "returns", "old_values", "terminated"))
def test_batcher_rejects_missing_value_fields(missing):
    sample = _ac_sample(4)
    object.__setattr__(sample, missing, None)
    with pytest.raises(ValueError, match=missing):
        _batcher()._pack_training_samples([sample])


@pytest.mark.parametrize("field", ("rewards", "returns", "old_values"))
def test_batcher_rejects_length_misaligned_fields(field):
    sample = _ac_sample(4)
    object.__setattr__(sample, field, np.zeros(3, dtype=np.float32))  # token_ids has 4
    with pytest.raises(ValueError, match="align"):
        _batcher()._pack_training_samples([sample])


@pytest.mark.parametrize("field", ("rewards", "returns", "old_values"))
def test_batcher_rejects_non_finite_fields(field):
    sample = _ac_sample(4)
    values = np.zeros(4, dtype=np.float32)
    values[2] = np.inf
    object.__setattr__(sample, field, values)
    with pytest.raises(ValueError, match="finite"):
        _batcher()._pack_training_samples([sample])


@pytest.mark.parametrize("field", ("rewards", "returns", "old_values"))
def test_batcher_finite_check_runs_after_the_float32_cast(field):
    # Review input (actor-critic R3 Task 3): 1e300 is finite in float64 but
    # overflows the float32 packing dtype; checking before the cast would
    # pack +inf silently.
    sample = _ac_sample(4)
    values = np.zeros(4, dtype=np.float64)
    values[2] = 1e300
    object.__setattr__(sample, field, values)
    with pytest.raises(ValueError, match="finite"):
        _batcher()._pack_training_samples([sample])


def test_microbatch_loss_kwargs_carry_returns_and_old_values():
    sample = _ac_sample(5, rollout_id=0)
    microbatch = _batcher()._pack_training_samples([sample])

    input_dict = microbatch.as_input_dict()
    loss_kwargs = input_dict["loss_kwargs"]
    assert set(loss_kwargs) == {
        "generator_logprobs",
        "temperature",
        "loss_mask",
        "advantages",
        "returns",
        "old_values",
    }
    np.testing.assert_array_equal(loss_kwargs["returns"].numpy(), sample.returns[1:].tolist() + [0.0] * 12)
    np.testing.assert_array_equal(loss_kwargs["old_values"].numpy(), sample.old_values[1:].tolist() + [0.0] * 12)
    # Rewards and spans stay microbatch fields for the Task 3 GAE write-back.
    assert "rewards" not in loss_kwargs
    assert microbatch.sample_spans[0].num_tokens == 4


# ---------------------------------------------------------------------------
# Combined actor-critic x R3 batcher: value fields AND routing rows
# ---------------------------------------------------------------------------

_LAYERS = 27
_TOP_K = 6


def _ac_replay_sample(
    length: int,
    *,
    rollout_id: int = 0,
    terminated=True,
    routed_experts=None,
) -> "ActorCriticTrainingSample":
    """One hand-built combined sample: value fields plus routing rows."""
    from titaninfra.rl.training import ActorCriticExpertReplayTrainingSample

    base = _ac_sample(length, rollout_id=rollout_id, terminated=terminated)
    if routed_experts is None:
        routed_experts = (
            np.arange((length - 1) * _LAYERS * _TOP_K, dtype=np.uint8).reshape(
                length - 1, _LAYERS, _TOP_K
            )
            % 64
        )
    return ActorCriticExpertReplayTrainingSample(
        min_policy_version=base.min_policy_version,
        max_policy_version=base.max_policy_version,
        rollout_id=base.rollout_id,
        token_ids=base.token_ids,
        loss_mask=base.loss_mask,
        logprobs=base.logprobs,
        advantage=base.advantage,
        rewards=base.rewards,
        terminated=base.terminated,
        returns=base.returns,
        old_values=base.old_values,
        routed_experts=routed_experts,
    )


def _combined_batcher(*, num_tokens: int = 16, per_sample_pad_multiple: int = 1):
    from titaninfra.rl.expert_replay import ExpertReplayConfig
    from titaninfra.rl.services.actor_critic.batcher import (
        ActorCriticExpertReplayBatcher,
    )

    return ActorCriticExpertReplayBatcher.Config(
        rdma_min_tensor_bytes=None,
        per_sample_pad_multiple=per_sample_pad_multiple,
        expert_replay=ExpertReplayConfig(enabled=True),
    ).build(
        num_tokens_per_microbatch_per_dp_rank=num_tokens,
        max_context_length=num_tokens,
        num_prompts_per_train_step=1,
        dp_degree=1,
        pad_id=0,
        temperature=1.0,
        num_topk_logprobs=0, replays_kept_sets=False,
    )


def test_combined_batcher_packs_value_fields_spans_and_routing_rows():
    from titaninfra.rl.services.actor_critic.batcher import (
        ActorCriticSampleSpan,
        ActorCriticTrainingMicrobatch,
    )

    sample_a = _ac_replay_sample(5, rollout_id=0, terminated=True)
    sample_b = _ac_replay_sample(4, rollout_id=1, terminated=False)

    microbatch = _combined_batcher()._pack_training_samples([sample_a, sample_b])

    assert isinstance(microbatch, ActorCriticTrainingMicrobatch)
    assert microbatch.input.numel() == 16
    # Value fields and spans follow the actor-critic packing exactly.
    for name in ("rewards", "returns", "old_values"):
        packed = getattr(microbatch, name)
        np.testing.assert_array_equal(packed[0:4].numpy(), getattr(sample_a, name)[1:])
        np.testing.assert_array_equal(packed[4:7].numpy(), getattr(sample_b, name)[1:])
        assert (packed[7:] == 0.0).all()
    assert microbatch.sample_spans == (
        ActorCriticSampleSpan(start=0, num_tokens=4, terminated=True),
        ActorCriticSampleSpan(start=4, num_tokens=3, terminated=False),
    )
    # The routing rows ride the model kwargs, aligned with the same layout:
    # real rows per sample, -1 per-sample padding and tail.
    container = microbatch.model_kwargs["routed_experts"]
    routes = container.tensor
    assert routes.shape == (16, _LAYERS, _TOP_K)
    assert routes.dtype == torch.int16
    np.testing.assert_array_equal(
        routes[0:4].numpy(), sample_a.routed_experts.astype(np.int16)
    )
    np.testing.assert_array_equal(
        routes[4:7].numpy(), sample_b.routed_experts.astype(np.int16)
    )
    assert (routes[7:] == -1).all()


def test_combined_batcher_rejects_a_sample_without_routing_rows():
    sample = _ac_replay_sample(4)
    object.__setattr__(sample, "routed_experts", None)
    with pytest.raises(ValueError, match="routed_experts"):
        _combined_batcher()._pack_training_samples([sample])


def test_combined_batcher_rejects_a_replay_sample_without_value_fields():
    from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample

    replay_only = ExpertReplayTrainingSample(
        min_policy_version=0,
        max_policy_version=0,
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        token_ids=np.arange(4, dtype=np.int64),
        loss_mask=np.zeros(4, dtype=bool),
        logprobs=np.zeros(4, dtype=np.float32),
        advantage=np.zeros(4, dtype=np.float32),
        routed_experts=np.zeros((3, _LAYERS, _TOP_K), dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="ActorCriticTrainingSample"):
        _combined_batcher()._pack_training_samples([replay_only])


def test_combined_batcher_config_requires_the_expert_replay_spec():
    from titaninfra.rl.services.actor_critic.batcher import (
        ActorCriticExpertReplayBatcher,
    )

    with pytest.raises(ValueError, match="expert_replay"):
        ActorCriticExpertReplayBatcher.Config(
            rdma_min_tensor_bytes=None, expert_replay=object()
        )


def test_real_batcher_factory_selects_the_combined_subclass_for_gae_plus_r3():
    from titaninfra.rl.expert_replay import ExpertReplayConfig
    from titaninfra.rl.services.actor_critic.batcher import (
        ActorCriticExpertReplayBatcher,
    )
    from titaninfra.rl.services.trainer import _default_batcher_factory

    batcher = _default_batcher_factory(
        num_tokens_per_microbatch_per_dp_rank=16,
        max_context_length=16,
        num_prompts_per_train_step=1,
        dp_degree=1,
        num_pp_microbatches=1,
        pad_id=0,
        temperature=1.0,
        rdma_min_tensor_bytes=None,
        hf_assets_path="unused",
        expert_replay=ExpertReplayConfig(enabled=True),
        actor_critic=True,
    )
    assert type(batcher) is ActorCriticExpertReplayBatcher
    assert batcher._expert_replay == ExpertReplayConfig(enabled=True)
