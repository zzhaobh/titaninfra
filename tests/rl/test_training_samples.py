"""RED-phase contract for the single-turn training-sample bridge (P2 Task 2).

Expected production interface (``titaninfra.rl.training``):

* ``rollout_to_training_sample(rollout, advantage, *, group_index=0,
  rollout_index=0)`` takes one trainable single-turn
  :class:`~titaninfra.rl.types.Rollout` and a finite scalar advantage, and
  returns the UPSTREAM
  ``torchtitan.rl.trainer.training_sample_builder.TrainingSample`` — the
  real upstream dataclass, not a titaninfra copy and not an
  external-framework
  ``RLEncodedSample``. Token layout is ``prompt + original completion`` with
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

Fail-loud contract: a non-trainable status (including ``ERROR_INFRA``), a
rollout that is not exactly one turn, a turn missing ``prompt_token_ids``,
a nonfinite or length-mismatched behavior-logprob field, or a non-scalar /
nonfinite advantage raises ``ValueError`` instead of producing a sample.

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


def test_multi_turn_rollout_is_rejected():
    turn = Turn(completion=_completion(request_id="r2"), prompt_token_ids=(10, 11, 12, 13))
    rollout = _rollout(turns=_rollout().turns + (turn,))
    with pytest.raises(ValueError, match="single-turn"):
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
# R3 expert replay: the bridge retains real routing rows on the sample
# ---------------------------------------------------------------------------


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
