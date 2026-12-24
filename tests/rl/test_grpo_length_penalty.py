"""Training-only length preference on binary GRPO groups."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from titaninfra.config import GRPOConfig, LengthPenaltyConfig
from titaninfra.rl.algorithms import advantages_for_groups
from titaninfra.rl.algorithms.grpo import group_advantages, score_grpo_group
from titaninfra.rl.diagnostics.metrics_projection import reward_scalars
from titaninfra.rl.scheduling.controller import (
    RunState,
    StepResult,
    SyncController,
    _attach_rollout_evidence,
    _record_rewards,
)
from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    TokenProvenance,
    Turn,
)


def _config(**overrides):
    return GRPOConfig(
        group_size=3,
        num_prompts_per_step=1,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        **overrides,
    )


def _response(slot, reward, *sizes, finish="stop", prompt=2):
    return Rollout(
        "s",
        0,
        RolloutStatus.COMPLETED,
        tuple(
            Turn(
                completion=Completion(
                    (42,) * n,
                    (-0.5,) * n,
                    finish if i == len(sizes) - 1 else "stop",
                    0,
                    {"role": "assistant", "content": "x"},
                    f"r{slot}-{i}",
                    provenance=TokenProvenance.BEHAVIOR,
                ),
                prompt_token_ids=(7,) * prompt,
            )
            for i, n in enumerate(sizes)
        ),
        RubricOutput(reward, {"accuracy": reward}),
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"free_tokens": True},
        {"free_tokens": -1},
        {"min_delta_tokens": 0},
        {"min_delta_tokens": 7, "ramp_tokens": 6},
        {"ramp_tokens": 2.0},
        {"max_penalty": 0},
        {"max_penalty": 1},
        {"max_penalty": float("nan")},
        {"max_penalty": True},
        {"free_tokens": "42"},
        {"unknown": 8},
    ],
)
def test_bounds(kwargs):
    with pytest.raises(ValidationError):
        LengthPenaltyConfig(**kwargs)


def test_off_keeps_old_payload_and_continuous_rubrics():
    cfg = _config()
    assert "length_penalty" not in cfg.model_dump(mode="json")
    assert _config(length_penalty=None).model_dump_json() == cfg.model_dump_json()
    raw = (-1.0, 0.4, 1.0)
    result = score_grpo_group(raw, (1, 450, 8888), cfg)
    assert result.raw_rewards == result.training_rewards == raw
    assert result.advantages == group_advantages(raw, cfg)
    assert not result.length_only
    assert _config(length_penalty={}).model_dump()["length_penalty"] == LengthPenaltyConfig().model_dump()


@pytest.mark.parametrize(
    "raw,lengths",
    [
        ((1, -1), (10, 2)),
        ((0.2, 0), (1, 2)),
        ((True, 1), (3, 3)),
        ((1, float("nan")), (1, 2)),
        ((1,), ()),
        ((1,), (False,)),
        ((1,), (-1,)),
        ((1,), (42.0,)),
    ],
)
def test_invalid_scores_and_lengths_fail_closed(raw, lengths):
    with pytest.raises(ValueError):
        score_grpo_group(raw, lengths, _config(length_penalty={}))


@pytest.mark.parametrize(
    "rewards,lengths",
    [
        ((), ()),
        ((1,), (3000,)),
        ((1, 1), (100, 319)),
        ((1, 1), (1000, 1063)),
        ((1, 1), (3289, 3289)),
        ((0, 0), (1, 16000)),
    ],
)
def test_no_signal_stays_excluded(rewards, lengths):
    score = score_grpo_group(rewards, lengths, _config(length_penalty={}))
    assert score.advantages is None
    assert not score.length_only
    assert score.training_rewards == rewards


def test_all_correct_uses_a_bounded_preference_even_when_normalized():
    score = score_grpo_group((1, 1, 1), (100, 320, 16000), _config(length_penalty={}))
    assert score.length_only
    assert score.penalties == pytest.approx((0, 0.2 * 64 / 2048, 0.2))
    assert score.advantages == pytest.approx((0.06875, 0.0625, -0.13125))
    score = score_grpo_group((1, 1), (800, 864), _config(length_penalty={}))
    assert score.advantages == pytest.approx((0.003125, -0.003125))


def test_short_wrong_cannot_win_or_affect_correct_baseline():
    cfg = _config(length_penalty={})
    score = score_grpo_group((0, 1, 1, 0), (1, 2000, 3024, 8000), cfg)
    assert score.training_rewards == (0, 1, 0.9, 0)
    assert score.advantages == group_advantages(score.training_rewards, cfg)
    assert score.advantages[1] > score.advantages[2] > score.advantages[0] == score.advantages[3]
    assert not score.length_only


def test_compact_slots_ignore_truncated_and_prompt_tokens_and_count_all_turns():
    cfg = _config(length_penalty={"free_tokens": 0, "min_delta_tokens": 2, "ramp_tokens": 10})
    group = RolloutGroup(
        "g",
        "s",
        (
            _response(0, 1, 5, prompt=100),
            _response(1, 1, 1, 1, finish="length"),
            _response(2, 1, 4, 6),
        ),
    )
    with pytest.raises(ValueError, match="compact"):
        advantages_for_groups((group,), cfg)
    selected = SyncController(None, None, None, cfg)._classify((group,))
    assert (selected.accepted, selected.excluded) == (2, 1)
    assert selected.excluded_by_reason["length"] == 1
    assert selected.admitted[0].advantages == pytest.approx((0.05, None, -0.05))
    assert _record_rewards(selected.admitted) == {"g": (1, 1, 1)}
    assert selected.admitted[0].rollouts == group.rollouts
    result = _attach_rollout_evidence(
        StepResult(RunState.COMMITTED, 1, 2, 1, 0, True),
        (group,),
        include_groups=True,
        excluded_by_reason=selected.excluded_by_reason,
        length_metrics=selected.length_metrics,
    )
    scalars = reward_scalars(result.rollout_metrics)
    assert scalars["reward/zero_variance_groups"] == 1
    assert scalars["reward/mean"] == 1
    assert scalars["reward/length_penalty/length_only_groups"] == 1
    assert scalars["reward/length_penalty/eligible_responses"] == 2
    assert scalars["reward/length_penalty/penalized_responses"] == 1
    assert scalars["reward/length_penalty/training_reward_mean"] == pytest.approx(0.95)
    assert selected.length_metrics["penalty_mean"] == pytest.approx(0.05)
    off = SyncController(None, None, None, _config())._classify((group,))
    assert not off.admitted and off.length_metrics == {}


def test_trainer_fallback_and_controller_agree_without_reshaping_attached_advantages():
    from titaninfra.rl.services.trainer import _build_training_sample_group

    cfg = _config(length_penalty={"free_tokens": 0, "min_delta_tokens": 2, "ramp_tokens": 4})
    group = RolloutGroup("g", "s", tuple(_response(i, 1, n) for i, n in enumerate((2, 4, 6))))
    (admitted,) = SyncController(None, None, None, cfg)._classify((group,)).admitted
    for item, expected in (
        (group, (0.1, 0, -0.1)),
        (admitted, (0.1, 0, -0.1)),
        (replace(group, advantages=(0.5, 0.0, -0.5)), (0.5, 0, -0.5)),
    ):
        samples = _build_training_sample_group(item, cfg, 2).training_samples
        assert [float(s.advantage[2]) for s in samples] == pytest.approx(expected)
        assert [int(s.loss_mask.sum()) for s in samples] == [2, 4, 6]
