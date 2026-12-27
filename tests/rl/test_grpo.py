"""RED-phase tests for GRPO advantage and loss semantics (P1 Task 3).

Covers the hand-computed cases from the task brief plus the agreed edge cases:
negative-advantage clip-min behavior, zero-effective-token sequences, length
mismatches, non-finite rewards, zero-variance groups, and per-sequence-mean
(not global token mean) reduction.

KL penalty is intentionally unimplemented in the pure domain objective: a
nonzero ``kl_coef`` must raise ``NotImplementedError`` rather than be silently
ignored, so every other config here pins ``kl_coef=0.0`` and no test asserts
any KL behavior (including invariance across different ``kl_coef`` values).
"""

import math

import pytest

from titaninfra.config import GRPOConfig
from titaninfra.rl.algorithms.grpo import group_advantages, grpo_objective


def _config(**overrides):
    # loss_reduction is pinned explicitly: the original sequence_mean tests
    # must not drift if the config default changes.
    kwargs = dict(
        group_size=2,
        num_prompts_per_step=1,
        clip_epsilon=0.2,
        kl_coef=0.0,  # KL is not part of the pure objective spec; see module docstring.
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="sequence_mean",
    )
    kwargs.update(overrides)
    return GRPOConfig(**kwargs)


def test_group_advantage_hand_calculation():
    values = group_advantages([0.0, 1.0], _config())
    assert isinstance(values, tuple)
    assert values == pytest.approx((-1.0, 1.0))


def test_zero_variance_group_is_not_trainable():
    assert group_advantages([1.0, 1.0], _config()) is None


def test_group_advantages_returns_none_for_nonfinite_rewards():
    for bad_reward in (math.inf, -math.inf, math.nan):
        assert group_advantages([0.0, bad_reward], _config()) is None


def test_group_advantages_uses_population_std():
    # rewards [1, 2, 3]: mean 2, ddof=0 std = sqrt(2/3) ~= 0.8165, so the
    # normalized advantages are (r - 2) / 0.8165 ~= (-1.2247, 0, 1.2247).
    # A ddof=1 std of 1.0 would instead give (-1, 0, 1); the values below pin
    # ddof=0. Tiny epsilon keeps either epsilon convention within tolerance.
    values = group_advantages([1.0, 2.0, 3.0], _config(group_size=3, advantage_epsilon=1e-9))
    assert values == pytest.approx((-1.2247449, 0.0, 1.2247449))


def test_group_advantage_denominator_matches_two_candidate_reference():
    # A budget-cut sibling is removed before estimation. Its placeholder slot
    # must not change the mean or population standard deviation of [correct,
    # task-defined failure], matching a group that had only those two siblings.
    reference = group_advantages([1.0, -1.0], _config(group_size=2))
    sparse_slots = (1.0, -1.0, None)
    candidates = [reward for reward in sparse_slots if reward is not None]
    observed = group_advantages(candidates, _config(group_size=3))
    assert observed == reference == pytest.approx((1.0, -1.0))
    assert group_advantages([1.0, -1.0, 100.0], _config(group_size=3)) != reference


def test_loss_uses_per_sequence_mean_then_batch_mean():
    # Both sequences have log-ratio log(1.1); lengths differ. Sequence means
    # therefore receive equal weight rather than global token weighting.
    loss = grpo_objective(
        new_logprobs=[[0.0953101798, 0.0953101798], [0.0953101798]],
        old_logprobs=[[0.0, 0.0], [0.0]], response_mask=[[1, 1], [1]],
        advantages=[1.0, 1.0], config=_config(),
    )
    assert loss == pytest.approx(-1.1, abs=1e-6)


def test_loss_is_sequence_mean_not_global_token_mean():
    # seq1: 1 token with ratio 1.0 -> surrogate 1.0; seq2: 3 tokens with
    # ratio 1.2 (= 1 + clip_eps, clip is a no-op) -> surrogate 1.2.
    # sequence_mean objective = (1.0 + 1.2) / 2 = 1.1  -> loss -1.1.
    # A global token mean would instead give (1.0 + 3*1.2)/4 = 1.15 -> loss -1.15.
    log_1_2 = math.log(1.2)
    loss = grpo_objective(
        new_logprobs=[[0.0], [log_1_2, log_1_2, log_1_2]],
        old_logprobs=[[0.0], [0.0, 0.0, 0.0]],
        response_mask=[[1], [1, 1, 1]],
        advantages=[1.0, 1.0], config=_config(),
    )
    assert loss == pytest.approx(-1.1)


def test_loss_ignores_masked_out_tokens():
    # Only the second token counts: the masked-out first token has an extreme
    # ratio (1.5) that would change the result if it leaked into either the
    # numerator or the denominator.
    loss = grpo_objective(
        new_logprobs=[[math.log(1.5), 0.0]],
        old_logprobs=[[0.0, 0.0]],
        response_mask=[[0, 1]],
        advantages=[1.0], config=_config(),
    )
    assert loss == pytest.approx(-1.0)


def test_loss_clips_ratio_above_upper_bound_for_positive_advantage():
    # A=+1, ratio=1.5: min(1.5, 1.2) = 1.2 -> objective 1.2 -> loss -1.2.
    loss = grpo_objective(
        new_logprobs=[[math.log(1.5)]],
        old_logprobs=[[0.0]],
        response_mask=[[1]],
        advantages=[1.0], config=_config(),
    )
    assert loss == pytest.approx(-1.2)


def test_loss_clip_min_keeps_unclipped_term_above_upper_bound_for_negative_advantage():
    # A=-1, ratio=1.5: min(-1.5, -1.2) = -1.5 (unclipped is pessimistic)
    # -> objective -1.5 -> loss +1.5.
    loss = grpo_objective(
        new_logprobs=[[math.log(1.5)]],
        old_logprobs=[[0.0]],
        response_mask=[[1]],
        advantages=[-1.0], config=_config(),
    )
    assert loss == pytest.approx(1.5)


def test_loss_clip_min_uses_clipped_term_below_lower_bound_for_negative_advantage():
    # A=-1, ratio=0.5: min(-0.5, -0.8) = -0.8 (clipped is pessimistic)
    # -> objective -0.8 -> loss +0.8.
    loss = grpo_objective(
        new_logprobs=[[math.log(0.5)]],
        old_logprobs=[[0.0]],
        response_mask=[[1]],
        advantages=[-1.0], config=_config(),
    )
    assert loss == pytest.approx(0.8)


def test_loss_supports_token_mean_reduction():
    # seq1: 1 token with ratio 1.0 -> surrogate 1.0; seq2: 3 tokens with
    # ratio 1.2 (== 1 + clip_eps, clip is a no-op) -> surrogate 1.2 each.
    # Global token-mean objective = (1.0 + 3*1.2) / 4 = 1.15 -> loss -1.15,
    # whereas sequence_mean would give (1.0 + 1.2)/2 = 1.1 -> loss -1.1.
    log_1_2 = math.log(1.2)
    loss = grpo_objective(
        new_logprobs=[[0.0], [log_1_2, log_1_2, log_1_2]],
        old_logprobs=[[0.0], [0.0, 0.0, 0.0]],
        response_mask=[[1], [1, 1, 1]],
        advantages=[1.0, 1.0], config=_config(loss_reduction="token_mean"),
    )
    assert loss == pytest.approx(-1.15)


def test_loss_token_mean_counts_only_effective_tokens_globally():
    # Same tokens as the sequence/token differentiator, but one seq2 token is
    # masked out: global objective = (1.0 + 2*1.2) / 3 ~= 1.1333333
    # -> loss -1.1333333. sequence_mean ignores this mask entirely (both
    # unmasked tokens of seq2 average to 1.2) and would give -1.1.
    log_1_2 = math.log(1.2)
    loss = grpo_objective(
        new_logprobs=[[0.0], [log_1_2, log_1_2, log_1_2]],
        old_logprobs=[[0.0], [0.0, 0.0, 0.0]],
        response_mask=[[1], [0, 1, 1]],
        advantages=[1.0, 1.0], config=_config(loss_reduction="token_mean"),
    )
    assert loss == pytest.approx(-1.1333333333333333)


def test_loss_token_mean_rejects_batch_without_effective_tokens():
    with pytest.raises(ValueError):
        grpo_objective(
            new_logprobs=[[0.0], [0.0]],
            old_logprobs=[[0.0], [0.0]],
            response_mask=[[1], [0]],
            advantages=[1.0, 1.0],
            config=_config(loss_reduction="token_mean"),
        )


def test_loss_rejects_unknown_loss_reduction():
    # ``batch_mean`` is outside the config Literal, so construct without
    # validation to prove the function itself rejects unknown modes.
    config = GRPOConfig.model_construct(
        group_size=2,
        num_prompts_per_step=1,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="batch_mean",
    )
    with pytest.raises(ValueError):
        grpo_objective(
            new_logprobs=[[0.0]],
            old_logprobs=[[0.0]],
            response_mask=[[1]],
            advantages=[1.0], config=config,
        )


def test_loss_rejects_new_old_logprob_length_mismatch():
    with pytest.raises(ValueError):
        grpo_objective(
            new_logprobs=[[0.0, 0.0]],
            old_logprobs=[[0.0]],
            response_mask=[[1, 1]],
            advantages=[1.0], config=_config(),
        )


def test_loss_rejects_mask_length_mismatch():
    with pytest.raises(ValueError):
        grpo_objective(
            new_logprobs=[[0.0, 0.0]],
            old_logprobs=[[0.0, 0.0]],
            response_mask=[[1]],
            advantages=[1.0], config=_config(),
        )


def test_loss_rejects_advantage_count_mismatch():
    with pytest.raises(ValueError):
        grpo_objective(
            new_logprobs=[[0.0]],
            old_logprobs=[[0.0]],
            response_mask=[[1]],
            advantages=[1.0, 1.0], config=_config(),
        )


def test_loss_rejects_sequence_with_zero_effective_tokens():
    with pytest.raises(ValueError):
        grpo_objective(
            new_logprobs=[[0.0, 0.0]],
            old_logprobs=[[0.0, 0.0]],
            response_mask=[[0, 0]],
            advantages=[1.0], config=_config(),
        )


def test_loss_rejects_unimplemented_kl_coef():
    with pytest.raises(NotImplementedError):
        grpo_objective(
            new_logprobs=[[0.0]],
            old_logprobs=[[0.0]],
            response_mask=[[1]],
            advantages=[1.0], config=_config(kl_coef=0.1),
        )


def test_loss_rejects_empty_batch():
    with pytest.raises(ValueError):
        grpo_objective(
            new_logprobs=[],
            old_logprobs=[],
            response_mask=[],
            advantages=[], config=_config(),
        )
