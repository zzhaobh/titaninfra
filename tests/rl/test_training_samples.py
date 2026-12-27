"""RED-phase contract for the single-turn training-sample bridge (P2 Task 2).

Expected production interface (``titaninfra.rl.training``):

* ``rollout_to_training_sample(rollout, advantage, *, group_index=0,
  rollout_index=0)`` takes one trainable single-turn
  :class:`~titaninfra.rl.types.Rollout` and a finite scalar advantage, and
  returns the UPSTREAM
  ``torchtitan.rl.trainer.training_sample_builder.TrainingSample`` — the
  real upstream dataclass, not a titaninfra copy and not an
  external-framework ``RLEncodedSample``. Token layout is ``prompt + original completion`` with
  the renderer's actual ``prompt_token_ids`` (never re-tokenized from text):
  prompt entries carry zero mask/logprob/advantage, completion logprobs stay
  the original behavior logprobs, and the completion mask follows
  provenance (``BEHAVIOR`` trains, ``RENDERED`` does not).
  ``group_index``/``rollout_index`` are the caller-supplied deterministic
  sibling indices for the upstream identity (never hashes).
* Every upstream field is asserted here: ``min_policy_version`` /
  ``max_policy_version`` (both the trained turn's policy version in the
  single-turn case), ``rollout_id`` (an upstream
  ``torchtitan.rl.rollout.types.RolloutTurnID`` marking the turn the sample
  begins at — turn 0), ``token_ids`` (int64), ``loss_mask`` (bool),
  ``logprobs`` (float32), ``advantage`` (float32, per-token, the scalar on
  completion positions and 0.0 elsewhere), and the text-only defaults
  ``images == ()`` / ``image_placeholders == ()``.

Fail-loud contract: a non-trainable status (including ``ERROR_INFRA``), an
empty rollout, a turn missing ``prompt_token_ids``, a nonfinite or
length-mismatched behavior-logprob field, or a non-scalar / nonfinite
advantage raises ``ValueError`` instead of producing a sample.

Continuous multi-turn contract (P2 multi-turn slice): a rollout whose later
turns all bridge with ``BridgeAction.EXTEND`` and an exact
``prompt_token_ids[:prompt_prefix_len]`` prefix of the accumulated sequence
packs into ONE continuous sample — turn 0 contributes the full prompt +
completion, every later turn contributes only ``prompt_token_ids[prefix_len:]``
+ completion. Only current-version BEHAVIOR spans carry original logprobs,
loss_mask=True and the episode advantage. Older spans admitted by latest_only
and prompt/environment deltas carry zeros in all three fields.
Invalid chains still raise ``ValueError``: a later turn whose
``bridge_action`` is not EXTEND (or missing), a wrong ``prompt_prefix_len``
(length or token mismatch against the accumulated sequence), or assistant
turns whose ``policy_version`` violates the admission policy.
Routed-experts artifacts are all-or-none per turn: all-absent keeps
the plain upstream sample class-for-class, all-present stitches into ONE
``ExpertReplayTrainingSample`` through the Task 5 continuous stitch, and a
mixed chain fails loudly naming the missing turns.

The token_mean GRPO oracle pinned by this task (one-token ratio 1.0 and
three-token ratio 1.2 -> loss ``-1.15`` vs the sequence_mean ``-1.1``)
already lives in ``tests/rl/test_grpo.py``
(``test_loss_supports_token_mean_reduction``); it is not duplicated here.
"""

import math

import numpy as np
import pytest
from torchtitan.rl.rollout.types import RolloutTurnID
from torchtitan.rl.trainer.training_sample_builder import TrainingSample

from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Turn

_PROMPT_TOKEN_IDS = (10, 11)
_COMPLETION_TOKEN_IDS = (12, 13)
_BEHAVIOR_LOGPROBS = (-0.2, -0.3)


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
        turns=(Turn(completion=completion or _completion(), prompt_token_ids=_PROMPT_TOKEN_IDS),),
    )
    kwargs.update(overrides)
    return Rollout(**kwargs)


def _canonical_sample() -> TrainingSample:
    return rollout_to_training_sample(_rollout(), 1.0)


def test_returns_the_real_upstream_training_sample():
    sample = _canonical_sample()
    assert isinstance(sample, TrainingSample)


def test_token_layout_is_prompt_plus_original_completion():
    sample = _canonical_sample()
    assert isinstance(sample.token_ids, np.ndarray)
    assert sample.token_ids.dtype == np.int64
    assert sample.token_ids.shape == (4,)
    np.testing.assert_array_equal(sample.token_ids, np.array([10, 11, 12, 13], dtype=np.int64))


def test_prompt_entries_are_masked_with_zero_logprob_and_zero_advantage():
    sample = _canonical_sample()
    np.testing.assert_array_equal(sample.loss_mask, np.array([False, False, True, True]))
    np.testing.assert_array_equal(
        sample.logprobs, np.array([0.0, 0.0, -0.2, -0.3], dtype=np.float32)
    )
    np.testing.assert_array_equal(sample.advantage, np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32))


def test_per_token_fields_match_upstream_dtypes_and_shapes():
    sample = _canonical_sample()
    assert isinstance(sample.loss_mask, np.ndarray)
    assert sample.loss_mask.dtype == np.bool_
    assert sample.loss_mask.shape == (4,)
    assert isinstance(sample.logprobs, np.ndarray)
    assert sample.logprobs.dtype == np.float32
    assert sample.logprobs.shape == (4,)
    assert isinstance(sample.advantage, np.ndarray)
    assert sample.advantage.dtype == np.float32
    assert sample.advantage.shape == (4,)


def test_policy_versions_come_from_the_trained_turn():
    sample = rollout_to_training_sample(_rollout(), 1.0)
    assert sample.min_policy_version == 3
    assert sample.max_policy_version == 3


def test_rollout_id_defaults_to_zero_group_and_rollout():
    sample = _canonical_sample()
    assert sample.rollout_id == RolloutTurnID(group_id=0, rollout_id=0, turn_id=0)


def test_rollout_id_uses_caller_supplied_group_and_rollout_index():
    sample = rollout_to_training_sample(_rollout(), 1.0, group_index=7, rollout_index=2)
    assert sample.rollout_id == RolloutTurnID(group_id=7, rollout_id=2, turn_id=0)


@pytest.mark.parametrize(
    "kwargs",
    ({"group_index": -1}, {"group_index": True}, {"rollout_index": 1.5}, {"rollout_index": "0"}),
)
def test_invalid_identity_indices_are_rejected(kwargs):
    with pytest.raises(ValueError, match="group_index|rollout_index"):
        rollout_to_training_sample(_rollout(), 1.0, **kwargs)


def test_images_and_placeholders_keep_the_upstream_text_only_defaults():
    sample = _canonical_sample()
    assert sample.images == ()
    assert sample.image_placeholders == ()


def test_rendered_provenance_masks_the_completion_out_of_the_loss():
    completion = _completion(provenance="rendered")
    sample = rollout_to_training_sample(_rollout(completion=completion), 1.0)
    # The original tokens are preserved untouched...
    np.testing.assert_array_equal(sample.token_ids, np.array([10, 11, 12, 13], dtype=np.int64))
    assert sample.logprobs.dtype == np.float32
    # ...but re-rendered tokens carry no behavior signal, so nothing trains.
    np.testing.assert_array_equal(sample.loss_mask, np.array([False, False, False, False]))
    np.testing.assert_array_equal(sample.advantage, np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32))


@pytest.mark.parametrize(
    "status",
    (
        RolloutStatus.ERROR_PARSE,
        RolloutStatus.ERROR_POLICY,
        RolloutStatus.ERROR_TIMEOUT,
        RolloutStatus.TRUNCATED_MAX_LENGTH,
        RolloutStatus.TRUNCATED_MAX_TURNS,
    ),
)
def test_policy_failure_and_truncated_rollouts_keep_original_training_tokens(status):
    """The controller admits these statuses through RolloutStatus.is_trainable;
    the bridge must preserve their sampled tokens instead of rejecting them."""
    sample = rollout_to_training_sample(_rollout(status=status), 1.0)
    np.testing.assert_array_equal(sample.token_ids, np.array([10, 11, 12, 13]))
    np.testing.assert_array_equal(sample.loss_mask, np.array([False, False, True, True]))
    np.testing.assert_array_equal(
        sample.logprobs, np.array([0.0, 0.0, -0.2, -0.3], dtype=np.float32)
    )


@pytest.mark.parametrize(
    "status",
    (
        RolloutStatus.ERROR_INFRA,
        RolloutStatus.ERROR_UNKNOWN,
        RolloutStatus.FIRST_PROMPT_TOO_LONG,
    ),
)
def test_non_trainable_rollout_is_rejected(status):
    rollout = _rollout(status=status)
    with pytest.raises(ValueError, match="trainable"):
        rollout_to_training_sample(rollout, 1.0)


def test_rollout_without_turns_is_rejected():
    rollout = _rollout(turns=())
    with pytest.raises(ValueError, match="turn"):
        rollout_to_training_sample(rollout, 1.0)


def test_missing_prompt_token_ids_is_rejected():
    rollout = _rollout(turns=(Turn(completion=_completion()),))
    with pytest.raises(ValueError, match="prompt"):
        rollout_to_training_sample(rollout, 1.0)


def test_nonfinite_behavior_logprob_is_rejected():
    # Domain records validate at construction; corrupt a frozen record the
    # way a foreign/hand-built adapter could, and require the bridge to
    # re-check instead of trusting the types.
    completion = _completion()
    object.__setattr__(completion, "behavior_logprobs", (-0.2, math.nan))
    with pytest.raises(ValueError, match="logprob"):
        rollout_to_training_sample(_rollout(completion=completion), 1.0)


def test_length_mismatched_behavior_logprobs_are_rejected():
    completion = _completion()
    object.__setattr__(completion, "behavior_logprobs", (-0.2,))
    with pytest.raises(ValueError, match="logprob"):
        rollout_to_training_sample(_rollout(completion=completion), 1.0)


@pytest.mark.parametrize("advantage", (math.nan, math.inf, -math.inf))
def test_nonfinite_advantage_is_rejected(advantage):
    with pytest.raises(ValueError, match="advantage"):
        rollout_to_training_sample(_rollout(), advantage)


@pytest.mark.parametrize("advantage", ([1.0], (1.0,), True))
def test_non_scalar_advantage_is_rejected(advantage):
    with pytest.raises(ValueError, match="advantage"):
        rollout_to_training_sample(_rollout(), advantage)


# ---------------------------------------------------------------------------
# Continuous multi-turn: every EXTEND turn appends delta + completion to ONE sample
# ---------------------------------------------------------------------------


def _extend_turn(
    *,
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
    """The brief's canonical two-turn chain: P0=(10,11) C0=(12,13), then the
    env prompt (10,11,12,13,14,15) whose prefix_len=4 prefix is exactly the
    accumulated sequence, plus C1=(16,17)."""
    return _rollout(turns=(_rollout().turns[0], _extend_turn(**turn_overrides)))


@pytest.mark.parametrize("explicit_spans", [False, True])
def test_latest_only_retains_stale_context_and_trains_current_tokens(explicit_spans):
    from dataclasses import replace

    from torchtitan.rl.trainer.batcher import Batcher
    from torchtitan.rl.trainer.training_sample_builder import TrainingSampleGroup

    from titaninfra.config import PartialRolloutConfig
    from titaninfra.rl.training import rollout_to_training_documents

    first = _rollout(_completion(policy_version=0)).turns[0]
    last = _extend_turn(policy_version=1)
    if explicit_spans:
        first = replace(first, completion=replace(first.completion, weight_version_spans=((0, 2, 0),)))
        last = replace(last, completion=replace(last.completion, weight_version_spans=((0, 1, 1), (1, 2, 1))))
    rollout = _rollout(turns=(first, last), policy_version=1)
    config = PartialRolloutConfig(mixed_version_policy="latest_only")
    sample, = rollout_to_training_documents(rollout, 2.0, group_index=0, rollout_index=0, partial_rollout=config)
    assert sample.token_ids.tolist() == list(range(10, 18))
    assert sample.loss_mask.tolist() == [False] * 6 + [True, True]
    batcher = Batcher.Config(rdma_min_tensor_bytes=None).build(
        num_tokens_per_microbatch_per_dp_rank=16, max_context_length=16,
        num_prompts_per_train_step=1, dp_degree=1, pad_id=0, temperature=1.0,
    )
    batch, accepted = batcher.add_training_samples(
        training_sample_group=TrainingSampleGroup(group_id=0, training_samples=[sample], metrics=[])
    )
    assert accepted and batch.global_loss_token_counts.item() == 2
    np.testing.assert_allclose(sample.logprobs, [0] * 6 + [-0.4, -0.5])
    np.testing.assert_allclose(sample.advantage, [0] * 6 + [2, 2])
    assert sample.min_policy_version == sample.max_policy_version == 1
    for mode in ("reject", "audit"):
        with pytest.raises(ValueError, match="policy_version"):
            rollout_to_training_sample(rollout, 2.0, partial_rollout=PartialRolloutConfig(mixed_version_policy=mode))


def test_latest_only_age_zero_to_one_multiturn_masks_old_query():
    """An age-0 first turn remains context while the age-1 turn alone trains."""
    from dataclasses import replace

    from titaninfra.config import PartialRolloutConfig
    turn0 = replace(
        _rollout().turns[0],
        completion=_completion(policy_version=0),
    )
    turn1 = _extend_turn(policy_version=1)
    rollout = _rollout(turns=(turn0, turn1), policy_version=1)

    sample = rollout_to_training_sample(
        rollout,
        1.5,
        group_index=4,
        rollout_index=9,
        partial_rollout=PartialRolloutConfig(mixed_version_policy="latest_only"),
    )

    assert type(sample) is TrainingSample
    assert sample.token_ids.tolist() == list(range(10, 18))
    # The age-0 completion is historical context. The intervening user delta
    # is also masked. Only the age-1 completion's query positions are trained.
    assert sample.loss_mask.tolist() == [False, False, False, False, False, False, True, True]
    np.testing.assert_allclose(sample.logprobs, [0.0] * 6 + [-0.4, -0.5])
    np.testing.assert_allclose(sample.advantage, [0.0] * 6 + [1.5, 1.5])
    assert sample.min_policy_version == sample.max_policy_version == 1
    assert sample.rollout_id == RolloutTurnID(group_id=4, rollout_id=9, turn_id=0)


def test_multi_turn_extend_rollout_builds_one_continuous_sample():
    """Replaces the old blanket multi-turn rejection: a valid EXTEND chain is
    accepted and flattens into a single continuous TrainingSample."""
    sample = rollout_to_training_sample(_extend_rollout(), 1.0, group_index=7, rollout_index=2)

    assert type(sample) is TrainingSample
    assert sample.token_ids.tolist() == [10, 11, 12, 13, 14, 15, 16, 17]
    assert sample.loss_mask.tolist() == [False, False, True, True, False, False, True, True]
    np.testing.assert_allclose(
        sample.logprobs, [0.0, 0.0, -0.2, -0.3, 0.0, 0.0, -0.4, -0.5], rtol=1e-6
    )
    np.testing.assert_allclose(sample.advantage, [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    assert sample.min_policy_version == 3
    assert sample.max_policy_version == 3
    # The continuous segment starts at turn 0 of the rollout identity.
    assert sample.rollout_id == RolloutTurnID(group_id=7, rollout_id=2, turn_id=0)
    assert sample.images == () and sample.image_placeholders == ()


def test_multi_turn_extend_chain_three_turns_appends_each_delta_and_completion():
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
    sample = rollout_to_training_sample(_rollout(turns=turns), 0.25)

    assert sample.token_ids.tolist() == [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    assert sample.loss_mask.tolist() == [
        False,
        False,
        True,
        True,
        False,
        False,
        True,
        True,
        False,
        False,
        True,
        True,
    ]
    np.testing.assert_allclose(
        sample.logprobs,
        [0.0, 0.0, -0.2, -0.3, 0.0, 0.0, -0.4, -0.5, 0.0, 0.0, -0.6, -0.7],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        sample.advantage,
        [0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 0.25, 0.25],
    )
    assert sample.min_policy_version == 3 and sample.max_policy_version == 3


@pytest.mark.parametrize("prompt_prefix_len", (0, 3, 5))
def test_multi_turn_extend_chain_rejects_wrong_prefix_length(prompt_prefix_len):
    rollout = _extend_rollout(prompt_prefix_len=prompt_prefix_len)
    with pytest.raises(ValueError, match="prefix"):
        rollout_to_training_sample(rollout, 1.0)


def test_multi_turn_extend_chain_rejects_prefix_token_mismatch():
    # prefix_len is correct (4) but the prefix tokens diverge from the
    # accumulated sequence at index 3.
    rollout = _extend_rollout(prompt_token_ids=(10, 11, 12, 99, 14, 15))
    with pytest.raises(ValueError, match="prefix"):
        rollout_to_training_sample(rollout, 1.0)


@pytest.mark.parametrize("bridge_action", ("full_render", "reject", None))
def test_multi_turn_extend_chain_rejects_non_extend_action(bridge_action):
    rollout = _extend_rollout(bridge_action=bridge_action)
    with pytest.raises(ValueError, match="EXTEND"):
        rollout_to_training_sample(rollout, 1.0)


def test_multi_turn_extend_chain_rejects_missing_prompt_prefix_len():
    rollout = _rollout(
        turns=(
            _rollout().turns[0],
            Turn(
                completion=_completion(request_id="r2"),
                prompt_token_ids=(10, 11, 12, 13, 14, 15),
                bridge_action="extend",
            ),
        )
    )
    with pytest.raises(ValueError, match="prefix"):
        rollout_to_training_sample(rollout, 1.0)


def test_multi_turn_extend_chain_rejects_missing_prompt_token_ids_on_later_turn():
    rollout = _rollout(
        turns=(
            _rollout().turns[0],
            _extend_turn(prompt_token_ids=(), prompt_prefix_len=0),
        )
    )
    with pytest.raises(ValueError, match="prompt"):
        rollout_to_training_sample(rollout, 1.0)


@pytest.mark.parametrize(
    "first_version, second_version, rollout_version",
    (
        (3, 4, 3),  # later turn sampled by a newer policy
        (3, 2, 3),  # later turn sampled by an older policy
        (4, 4, 3),  # both completions agree but differ from the rollout
    ),
)
def test_multi_turn_extend_chain_rejects_mixed_policy_versions(
    first_version, second_version, rollout_version
):
    first = Turn(
        completion=_completion(policy_version=first_version),
        prompt_token_ids=(10, 11),
    )
    second = _extend_turn(policy_version=second_version)
    rollout = _rollout(turns=(first, second), policy_version=rollout_version)
    with pytest.raises(ValueError, match="policy_version"):
        rollout_to_training_sample(rollout, 1.0)


@pytest.mark.parametrize("missing_turn", (0, 1))
def test_multi_turn_extend_chain_rejects_mixed_routed_experts_presence(missing_turn):
    """Artifacts are all-or-none per turn: a chain where only one turn
    carries a capture fails loudly, naming the missing turn."""
    payload = np.arange(8 * 27 * 6, dtype=np.uint8).reshape(8, 27, 6) % 64
    artifact = _artifact(payload)
    turn0 = Turn(
        completion=_completion(routed_experts=None if missing_turn == 0 else artifact),
        prompt_token_ids=(10, 11),
    )
    turn1 = _extend_turn(routed_experts=None if missing_turn == 1 else artifact)
    with pytest.raises(ValueError, match="all-or-none") as excinfo:
        rollout_to_training_sample(_rollout(turns=(turn0, turn1)), 1.0)
    assert str(missing_turn) in str(excinfo.value)


def test_multi_turn_extend_chain_with_a_non_completion_turn_is_structural_not_missing():
    """A corrupt/foreign turn record (non-Completion completion) fails as a
    STRUCTURAL error before the all-or-none presence resolution — it is
    never reported as a missing artifact, even when another turn carries a
    capture. (Turn validates at construction, so the corruption is forged
    the way a hand-built adapter could.)"""
    from types import SimpleNamespace

    artifact = _artifact(np.zeros((3, 27, 6), dtype=np.uint8))
    corrupt = _extend_turn()
    object.__setattr__(corrupt, "completion", SimpleNamespace(token_ids=(16, 17)))
    turns = (
        Turn(
            completion=_completion(routed_experts=artifact),
            prompt_token_ids=(10, 11),
        ),
        corrupt,
    )
    with pytest.raises(ValueError, match="must be a Completion"):
        rollout_to_training_sample(_rollout(turns=turns), 1.0)


def test_multi_turn_extend_chain_with_artifacts_on_every_turn_stitches_one_sample():
    """Every turn carrying a capture yields ONE ExpertReplayTrainingSample:
    the token layout, mask, logprobs, advantage, versions and identity are
    byte-identical to the artifact-free twin, and ``routed_experts`` is the
    continuous stitch (turn 0's full rows, then each later turn's rows from
    the previous completion's final-token boundary)."""
    from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample

    turn0_payload = np.arange(3 * 27 * 6, dtype=np.uint8).reshape(3, 27, 6) % 64
    turn1_payload = (np.arange(7 * 27 * 6, dtype=np.uint8).reshape(7, 27, 6) + 1) % 64
    turns = (
        Turn(
            completion=_completion(routed_experts=_artifact(turn0_payload)),
            prompt_token_ids=(10, 11),
        ),
        _extend_turn(routed_experts=_artifact(turn1_payload)),
    )
    sample = rollout_to_training_sample(
        _rollout(turns=turns), 1.0, group_index=7, rollout_index=2
    )
    plain = rollout_to_training_sample(
        _rollout(turns=(_rollout().turns[0], _extend_turn())),
        1.0,
        group_index=7,
        rollout_index=2,
    )

    assert isinstance(sample, ExpertReplayTrainingSample)
    assert type(plain) is TrainingSample
    np.testing.assert_array_equal(sample.token_ids, plain.token_ids)
    np.testing.assert_array_equal(sample.loss_mask, plain.loss_mask)
    np.testing.assert_array_equal(sample.logprobs, plain.logprobs)
    np.testing.assert_array_equal(sample.advantage, plain.advantage)
    assert sample.min_policy_version == plain.min_policy_version == 3
    assert sample.max_policy_version == plain.max_policy_version == 3
    assert sample.rollout_id == plain.rollout_id == RolloutTurnID(
        group_id=7, rollout_id=2, turn_id=0
    )
    # Continuous stream is 8 tokens, so 7 rows: turn 0's 3 rows, then turn
    # 1's rows from index 3 (the boundary row routing turn 0's last token).
    expected = np.concatenate([turn0_payload, turn1_payload[3:]], axis=0)
    assert sample.routed_experts.shape == (7, 27, 6)
    np.testing.assert_array_equal(sample.routed_experts, expected)
    assert sample.routed_experts.flags.c_contiguous
    assert not sample.routed_experts.flags.writeable


def test_r3_extend_response_origins_keep_request_ids_and_sample_relative_label_ranges():
    from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample, ResponseOriginRange
    from titaninfra.rl.training import rollout_to_training_documents

    turn0_payload = np.zeros((3, 27, 6), dtype=np.uint8)
    turn1_payload = np.ones((7, 27, 6), dtype=np.uint8)
    turn0 = Turn(
        completion=_completion(
            request_id="request-turn-0", routed_experts=_artifact(turn0_payload)
        ),
        prompt_token_ids=(10, 11),
    )
    turn1 = _extend_turn(
        request_id="request-turn-1", routed_experts=_artifact(turn1_payload)
    )

    (sample,) = rollout_to_training_documents(
        _rollout(turns=(turn0, turn1)),
        1.0,
        group_index=0,
        rollout_index=0,
        record_response_origins=True,
    )

    assert isinstance(sample, ExpertReplayTrainingSample)
    assert sample.response_origins == (
        ResponseOriginRange("request-turn-0", 1, 3, 0, 0, 3),
        ResponseOriginRange("request-turn-1", 5, 7, 1, 0, 3),
    )
    assert sample.response_origin is None  # Legacy single-range field is ambiguous for multi-turn.
    assert sample.loss_mask.tolist() == [False, False, True, True, False, False, True, True]


def test_rendered_query_rewrite_packs_only_the_actions_sampled_in_each_segment():
    import asyncio
    from dataclasses import replace

    from tests.rl.test_message_env import TrackingEnv, _make_renderer, _run, _sample, _ScriptedGenerateIds
    from titaninfra.config import MessageRolloutConfig
    from titaninfra.data.schema import HistoryAction, HistoryPolicy
    from titaninfra.rl.environments import EnvStep
    from titaninfra.rl.training import rollout_to_training_documents

    renderer, tokenizer = _make_renderer()
    policy = HistoryPolicy(per_type={"text": HistoryAction(action="drop")})
    steps = iter((
        EnvStep(({"role": "user", "content": "Calculate 5+7."},), user_query=True),
        EnvStep(done=True),
    ))
    generate = _ScriptedGenerateIds(tokenizer, [("4", "stop"), ("12", "stop")])

    async def with_routes(request_id, prompt):
        answer = await generate(request_id, prompt)
        rows = len(prompt) + len(answer.token_ids) - 1
        routes = _artifact(np.full((rows, 27, 6), len(generate.calls), dtype=np.uint8))
        return replace(answer, routed_experts=routes)

    rollout = asyncio.run(_run(
        _sample(), environment=TrackingEnv(on_step=lambda _: next(steps)), renderer=renderer,
        generate_ids_fn=with_routes, config=MessageRolloutConfig(history_policy=policy),
    ))
    documents = rollout_to_training_documents(
        rollout, 1.0, group_index=0, rollout_index=0, record_response_origins=True,
    )
    assert len(documents) == len(rollout.turns) == 2
    for index, (document, turn) in enumerate(zip(documents, rollout.turns, strict=True)):
        assert document.rollout_id.turn_id == index
        assert document.response_origins[0].segment_index == index
        assert document.response_origins[0].request_id == turn.completion.request_id
        assert not document.loss_mask[:len(turn.prompt_token_ids)].any()
        assert tuple(document.token_ids[document.loss_mask]) == turn.completion.token_ids
        np.testing.assert_allclose(document.logprobs[document.loss_mask], turn.completion.behavior_logprobs)


def test_r3_history_rewrite_segments_keep_response_origins_and_mask_rewritten_history():
    import torch

    from tests.rl.test_loss_observer import _FakeInnerLoss
    from titaninfra.config import ExpertReplayConfig, GRPOConfig, RolloutParityConfig
    from titaninfra.data.schema import HistoryPolicy
    from titaninfra.rl.agent.trajectory import HistoryRewriteProof
    from titaninfra.rl.diagnostics.loss_observer import LogprobULPObserver
    from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample, ResponseOriginRange
    from titaninfra.rl.services.trainer import _build_training_sample_group, _default_batcher_factory
    from titaninfra.rl.types import BridgeAction, RolloutGroup

    parent_completion = _completion(
        request_id="request-parent",
        routed_experts=_artifact(np.zeros((2, 27, 6), dtype=np.uint8)),
    )
    parent = Turn(completion=parent_completion, prompt_token_ids=(10,), query_start=0)
    child_prompt = (20, 10, 11, 12)
    proof = HistoryRewriteProof.create(
        before_tokens=parent.prompt_token_ids + parent.completion.token_ids,
        after_tokens=child_prompt,
        policy=HistoryPolicy(keep_last_n=1),
    )
    child = Turn(
        completion=_completion(
            request_id="request-child",
            routed_experts=_artifact(np.ones((5, 27, 6), dtype=np.uint8)),
        ),
        prompt_token_ids=child_prompt,
        prompt_prefix_len=0,
        bridge_action=BridgeAction.FULL_RENDER,
        history_rewrite=proof,
        query_start=1,
    )
    rollout = _rollout(turns=(parent, child))

    replay = ExpertReplayConfig(enabled=True)
    algorithm = GRPOConfig(
        group_size=2,
        num_prompts_per_step=1,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        expert_replay=replay,
        loss_reduction="token_mean",
    )
    group = RolloutGroup("g0", rollout.sample_id, (rollout,), advantages=(1.0,))
    converted = _build_training_sample_group(group, algorithm, 0, record_response_origins=True)
    first, rewritten = converted.training_samples

    assert isinstance(first, ExpertReplayTrainingSample)
    assert isinstance(rewritten, ExpertReplayTrainingSample)
    assert first.response_origins == (
        ResponseOriginRange("request-parent", 0, 2, 0, 0, 3),
    )
    assert rewritten.response_origins == (
        ResponseOriginRange("request-child", 3, 5, 1, 1, 3),
    )
    assert rewritten.token_ids.tolist() == [20, 10, 11, 12, 12, 13]
    assert rewritten.loss_mask.tolist() == [False, False, False, False, True, True]
    np.testing.assert_allclose(rewritten.logprobs, [0, 0, 0, 0, -0.2, -0.3])

    batcher = _default_batcher_factory(
        expert_replay=replay,
        rdma_min_tensor_bytes=None,
        hf_assets_path=None,
        pad_id=0,
        num_tokens_per_microbatch_per_dp_rank=16,
        max_context_length=16,
        num_prompts_per_train_step=1,
        dp_degree=1,
        temperature=1.0,
    )
    batch, trainable = batcher.add_training_samples(training_sample_group=converted)
    assert trainable and batch.global_loss_token_counts.tolist() == [4]
    leaves = [[row[0] for row in rows] for rows in batch.microbatch_groups]
    observer = LogprobULPObserver(
        _FakeInnerLoss(global_vocab_size=32),
        parity=RolloutParityConfig(mode="native", max_mean_abs_diff=4.0, max_exceed_fraction=1.0),
    )
    observer.reset(microbatch_groups=leaves)
    for rows in leaves:
        for leaf in rows:
            for span in leaf.response_spans:
                route_id = 0 if span.request_id == "request-parent" else 1
                routes = leaf.model_kwargs["routed_experts"].tensor[span.start:span.stop]
                assert torch.all(routes == route_id)
            logits = torch.zeros((leaf.labels.numel(), 32))
            # Match ordinary action scores exactly enough for the reporting tolerance.
            for index in leaf.loss_mask.nonzero().flatten().tolist():
                logprob = leaf.generator_logprobs[index]
                logits[index, leaf.labels[index]] = (31 / torch.expm1(-logprob)).log()
            # Inject a single mismatch into the last token owned by the rewritten request.
            for span in leaf.response_spans:
                if span.request_id == "request-child":
                    logits[span.stop - 1].zero_()
            observer(
                logits,
                leaf.labels,
                generator_logprobs=leaf.generator_logprobs,
                loss_mask=leaf.loss_mask,
                advantages=leaf.advantages,
                temperature=leaf.temperature,
            )

    report = observer.drain()
    assert report["count"] == 4
    origin = report["parity"]["first_above_tolerance"]
    assert (origin["request_id"], origin["turn_index"], origin["segment_index"], origin["token_offset"]) == (
        "request-child", 1, 1, 1,
    )
    assert origin["behavior_version"] == 3


def test_multi_turn_extend_chain_three_turn_artifacts_cover_every_position_once():
    """Three turns: the stitched rows equal continuous tokens - 1 exactly,
    with per-turn constant payloads proving each row's source turn."""
    from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample

    turns = (
        Turn(
            completion=_completion(routed_experts=_artifact(np.full((3, 27, 6), 1, dtype=np.uint8))),
            prompt_token_ids=(10, 11),
        ),
        _extend_turn(routed_experts=_artifact(np.full((7, 27, 6), 2, dtype=np.uint8))),
        _extend_turn(
            token_ids=(20, 21),
            behavior_logprobs=(-0.6, -0.7),
            request_id="r3",
            prompt_token_ids=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19),
            prompt_prefix_len=8,
            routed_experts=_artifact(np.full((11, 27, 6), 3, dtype=np.uint8)),
        ),
    )
    sample = rollout_to_training_sample(_rollout(turns=turns), 0.25)

    assert isinstance(sample, ExpertReplayTrainingSample)
    assert sample.token_ids.size == 12
    assert sample.routed_experts.shape == (11, 27, 6)
    # 3 rows from turn 0, 4 from turn 1 (delta 2 + completion 2), 4 from
    # turn 2 — every continuous position routed exactly once.
    np.testing.assert_array_equal(
        sample.routed_experts[:, 0, 0],
        np.array([1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=np.uint8),
    )


def test_multi_turn_extend_chain_artifact_layer_or_top_k_mismatch_is_rejected():
    """A turn whose capture disagrees with the chain's (layers, top_k)
    topology fails before a sample exists."""
    import base64
    import io

    from titaninfra.config import ExpertReplayConfig
    from titaninfra.rl.expert_replay import decode_routed_experts

    narrow = np.zeros((7, 27, 5), dtype=np.uint8)
    buffer = io.BytesIO()
    np.save(buffer, narrow)
    narrow_artifact = decode_routed_experts(
        base64.b64encode(buffer.getvalue()).decode("ascii"),
        rows=narrow.shape[0],
        spec=ExpertReplayConfig(enabled=True, top_k=5),
    )
    turns = (
        Turn(
            completion=_completion(
                routed_experts=_artifact(np.zeros((3, 27, 6), dtype=np.uint8))
            ),
            prompt_token_ids=(10, 11),
        ),
        _extend_turn(routed_experts=narrow_artifact),
    )
    with pytest.raises(ValueError, match="shape"):
        rollout_to_training_sample(_rollout(turns=turns), 1.0)


@pytest.mark.parametrize("bridge_action", ("full_render", "reject", None))
def test_multi_turn_extend_chain_with_artifacts_still_rejects_non_extend(bridge_action):
    artifact = _artifact(np.zeros((7, 27, 6), dtype=np.uint8))
    turns = (
        Turn(
            completion=_completion(
                routed_experts=_artifact(np.zeros((3, 27, 6), dtype=np.uint8))
            ),
            prompt_token_ids=(10, 11),
        ),
        _extend_turn(bridge_action=bridge_action, routed_experts=artifact),
    )
    with pytest.raises(ValueError, match="EXTEND"):
        rollout_to_training_sample(_rollout(turns=turns), 1.0)


def test_multi_turn_extend_chain_with_artifacts_still_rejects_mixed_policy_versions():
    artifact0 = _artifact(np.zeros((3, 27, 6), dtype=np.uint8))
    artifact1 = _artifact(np.zeros((7, 27, 6), dtype=np.uint8))
    turns = (
        Turn(
            completion=_completion(policy_version=3, routed_experts=artifact0),
            prompt_token_ids=(10, 11),
        ),
        _extend_turn(policy_version=4, routed_experts=artifact1),
    )
    with pytest.raises(ValueError, match="policy_version"):
        rollout_to_training_sample(_rollout(turns=turns), 1.0)


def test_multi_turn_extend_chain_with_artifacts_still_rejects_nonfinite_logprobs():
    import math

    artifact0 = _artifact(np.zeros((3, 27, 6), dtype=np.uint8))
    artifact1 = _artifact(np.zeros((7, 27, 6), dtype=np.uint8))
    # Domain records validate at construction; corrupt a frozen record the
    # way a foreign/hand-built adapter could — the bridge re-checks.
    corrupt = _extend_turn(routed_experts=artifact1)
    object.__setattr__(corrupt.completion, "behavior_logprobs", (-0.4, math.nan))
    turns = (
        Turn(
            completion=_completion(routed_experts=artifact0),
            prompt_token_ids=(10, 11),
        ),
        corrupt,
    )
    with pytest.raises(ValueError, match="finite"):
        rollout_to_training_sample(_rollout(turns=turns), 1.0)


def test_multi_turn_extend_chain_rejects_non_trainable_status():
    rollout = _extend_rollout()
    rollout = Rollout(
        sample_id=rollout.sample_id,
        policy_version=rollout.policy_version,
        status=RolloutStatus.ERROR_INFRA,
        turns=rollout.turns,
    )
    with pytest.raises(ValueError, match="trainable"):
        rollout_to_training_sample(rollout, 1.0)


# ---------------------------------------------------------------------------
# R3 expert replay: the bridge retains real routing rows on the sample
# ---------------------------------------------------------------------------


def _artifact(payload: np.ndarray):
    """Encode a routing array through the real Task 1 wire decoder."""
    import base64
    import io

    from titaninfra.config import ExpertReplayConfig
    from titaninfra.rl.expert_replay import decode_routed_experts

    buffer = io.BytesIO()
    np.save(buffer, payload)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return decode_routed_experts(
        encoded, rows=payload.shape[0], spec=ExpertReplayConfig(enabled=True)
    )


def test_completion_routed_experts_are_retained_on_the_training_sample():
    """A completion carrying a Task 1 artifact yields the
    ExpertReplayTrainingSample subclass whose routed_experts decode to the same
    rows (len(prompt + completion) - 1, dense layer 0 included)."""
    from titaninfra.rl.expert_replay.sample import ExpertReplayTrainingSample

    payload = np.arange(4 * 27 * 6, dtype=np.uint8).reshape(4, 27, 6) % 64
    completion = _completion(
        token_ids=(12, 13, 14),
        behavior_logprobs=(-0.2, -0.3, -0.4),
        routed_experts=_artifact(payload),
    )
    sample = rollout_to_training_sample(_rollout(completion=completion), 1.0)

    assert isinstance(sample, ExpertReplayTrainingSample)
    assert type(sample) is not TrainingSample
    assert isinstance(sample.routed_experts, np.ndarray)
    assert sample.routed_experts.shape == (4, 27, 6)
    assert sample.routed_experts.dtype == np.uint8
    np.testing.assert_array_equal(sample.routed_experts, payload)


def test_completion_without_routed_experts_keeps_the_plain_upstream_sample():
    sample = _canonical_sample()

    assert type(sample) is TrainingSample
    assert not hasattr(sample, "routed_experts")


# ---------------------------------------------------------------------------
# IF-shaped three-turn rollout: continuous EXTEND invariants
# ---------------------------------------------------------------------------


def test_if_shaped_three_turn_rollout_packs_each_assistant_span_exactly_once():
    """The IF three-turn shape — two user follow-up deltas between three
    sampled completions — packs into ONE continuous TrainingSample with every
    historical assistant span occurring exactly once, zero loss/logprob/
    advantage on prompt and user/environment deltas, and one policy version
    across all turns (the artifact-free chain keeps the plain sample class;
    the stitched R3 variant is pinned above)."""
    turns = (
        _rollout().turns[0],
        _extend_turn(),  # delta (14, 15) is the first user follow-up
        _extend_turn(
            token_ids=(20, 21),
            behavior_logprobs=(-0.6, -0.7),
            request_id="r3",
            prompt_token_ids=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19),
            prompt_prefix_len=8,
        ),
    )
    sample = rollout_to_training_sample(_rollout(turns=turns), 0.5)

    tokens = sample.token_ids.tolist()
    assert tokens == [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    # Historical assistant spans occur exactly once each — never re-rendered.
    for token in (12, 13, 16, 17, 20, 21):
        assert tokens.count(token) == 1
    # Prompt and user/environment deltas carry zero loss, logprob, advantage.
    for position in (0, 1, 4, 5, 8, 9):
        assert not sample.loss_mask[position]
        assert sample.logprobs[position] == 0.0
        assert sample.advantage[position] == 0.0
    # Every assistant span trains with the original behavior logprobs.
    assistant_positions = [2, 3, 6, 7, 10, 11]
    assert sample.loss_mask[assistant_positions].all()
    np.testing.assert_allclose(
        sample.logprobs[assistant_positions], [-0.2, -0.3, -0.4, -0.5, -0.6, -0.7], rtol=1e-6
    )
    np.testing.assert_allclose(sample.advantage[assistant_positions], 0.5)
    # One policy version across all three turns.
    assert sample.min_policy_version == 3
    assert sample.max_policy_version == 3
    assert sample.rollout_id == RolloutTurnID(group_id=0, rollout_id=0, turn_id=0)
