"""Rollout health and diagnostic coverage at their respective observation scopes."""

from dataclasses import replace

import pytest

from titaninfra.rl.diagnostics.metrics_projection import reward_scalars, rollout_scalars, train_scalars
from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups
from titaninfra.rl.diagnostics.train_metrics import combine_rank_metrics
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, RubricOutput, Turn


def _turn(token_ids, finish_reason="stop", *, wall_time_ms=None):
    return Turn(
        completion=Completion(
            token_ids=token_ids,
            behavior_logprobs=(-0.1,) * len(token_ids),
            finish_reason=finish_reason,
            policy_version=0,
            message={"role": "assistant", "content": "answer"},
            request_id="request",
            wall_time_ms=wall_time_ms,
        ),
        prompt_token_ids=(99,),
    )


@pytest.mark.parametrize("scores, expected", [((1, 1), 0), ((0, 1), 2), ((1, None), 0)])
def test_accepted_trajectories_excludes_length_before_testing_reward_variance(scores, expected):
    completed = tuple(
        Rollout("s", 0, RolloutStatus.COMPLETED, (_turn((1,)),), RubricOutput(x) if x is not None else None)
        for x in scores
    )
    cut = Rollout("s", 0, RolloutStatus.TRUNCATED_MAX_LENGTH, (_turn((2,), "length"),), RubricOutput(0))
    summary = summarize_rollout_groups([RolloutGroup("g", "s", (*completed, cut))])
    assert summary["signals"]["accepted_trajectories"] == expected
    assert reward_scalars(summary)["reward/accepted_trajectories"] == expected
    assert summary["rewards"]["per_group"][0]["rewards"] == [x for x in scores if x is not None]
    assert summary["rewards"]["zero_variance_groups"] == int(expected == 0)


def test_status_only_cut_cannot_be_ranked_or_reported_as_accepted():
    from titaninfra.rl.rubrics.composed import is_group_candidate

    cut = Rollout("s", 0, RolloutStatus.TRUNCATED_MAX_LENGTH, (_turn((2,)),), RubricOutput(1))
    group = RolloutGroup("g", "s", (cut,))
    assert not is_group_candidate(cut)
    assert group.candidate_indices == ()
    with pytest.raises(ValueError, match="accepted_trajectories"):
        summarize_rollout_groups([group], accepted_trajectories=1)


def test_accepted_trajectories_ignores_repetition_before_testing_reward_variance():
    done = Rollout("s", 0, RolloutStatus.COMPLETED, (_turn((1,)),), RubricOutput(1))
    repeat = Rollout("s", 0, RolloutStatus.REPETITION, (_turn((2,), "repetition"),), RubricOutput(0))
    summary = summarize_rollout_groups([RolloutGroup("g", "s", (done, repeat))])
    assert summary["signals"]["accepted_trajectories"] == 0


@pytest.mark.parametrize("count", [-1, True, 0.0, 1])
def test_rollout_summary_rejects_invalid_admission_count(count):
    with pytest.raises(ValueError, match="accepted_trajectories"):
        summarize_rollout_groups([], accepted_trajectories=count)


def test_rollout_signals_distinguish_slots_turns_and_sampled_trajectories():
    complete = RolloutStatus.COMPLETED
    infra_error = RolloutStatus.ERROR_INFRA
    one_token = _turn((1,))
    groups = [
        RolloutGroup(
            "group",
            "sample",
            (
                Rollout("sample", 0, complete, (one_token,), RubricOutput(1)),
                Rollout("sample", 0, complete, (one_token,), RubricOutput(0)),
                Rollout("sample", 0, complete, (_turn((2, 3)), _turn((4, 5, 6)))),
                Rollout(
                    "sample", 0, RolloutStatus.TRUNCATED_MAX_LENGTH, (_turn((7, 8, 9, 10), "length"),), RubricOutput(1)
                ),
                Rollout("sample", 0, infra_error, ()),
                Rollout("sample", 0, infra_error, ()),
                Rollout("sample", 0, RolloutStatus.REPETITION, (_turn((20,), "repetition"),), RubricOutput(0)),
            ),
        )
    ]

    summary = summarize_rollout_groups(groups)
    rollout = rollout_scalars(summary, status_counts=None)
    reward = reward_scalars(summary)

    assert rollout["rollout/num_turns"] == 5
    assert rollout["rollout/sampled_trajectories"] == 4
    assert rollout["rollout/trajectory_tokens_p50"] == 1
    assert rollout["rollout/trajectory_tokens_p90"] == 5
    assert rollout["rollout/trajectory_tokens_p99"] == 5
    assert rollout["rollout/response_tokens_p99"] == 3
    assert rollout["rollout/status_error_infra"] == 2
    assert rollout["rollout/length_excluded"] == 1
    assert rollout["rollout/completed_eligible"] == 3
    assert rollout["rollout/completed_eligible_ratio"] == 0.75
    assert rollout["rollout/duplicate_rollouts_count"] == 2
    assert rollout["rollout/duplicate_sampled_trajectories"] == 1
    assert rollout["rollout/duplicate_sampled_trajectory_ratio"] == 0.25
    # Three numeric rewards without task outcomes supply no pass@k draws.
    assert reward["reward/success_known"] == 0
    assert reward["reward/success_unknown"] == 3
    assert reward["reward/success_coverage"] == 0.0
    assert "reward/success_rate" not in reward
    assert not any(key.startswith("rollout/pass_at_") for key in rollout)
    assert reward["reward/scored"] == 3
    assert reward["reward/positive"] == 1
    assert reward["reward/positive_eligible"] == 1
    assert reward["reward/score_eligible"] == 4
    assert reward["reward/scored_eligible"] == 3
    assert reward["reward/missing_eligible"] == 1
    assert reward["reward/scored_eligible_ratio"] == 0.75


def test_pass_at_k_group_counts_require_k_known_task_outcomes():
    groups = [
        RolloutGroup(
            f"group-{known}",
            "sample",
            tuple(
                Rollout(
                    "sample",
                    0,
                    RolloutStatus.COMPLETED,
                    (_turn((index,)),),
                    RubricOutput(0.25, success=(index == 0) if index < known else None),
                )
                for index in range(4)
            ),
        )
        for known in (3, 4)
    ]
    rollout = rollout_scalars(summarize_rollout_groups(groups), status_counts=None)

    assert rollout["rollout/pass_at_2_groups"] == 2
    assert rollout["rollout/pass_at_4_groups"] == 1
    assert rollout["rollout/pass_at_4"] == 1.0
    assert "rollout/pass_at_8_groups" not in rollout


def test_rollout_signal_uses_explicit_rubric_extraction_and_two_scores_for_variance():
    complete = RolloutStatus.COMPLETED
    turn = _turn((1,))
    groups = [
        RolloutGroup(
            "first",
            "sample",
            (
                Rollout("sample", 0, complete, (turn,), RubricOutput(0, breakdown={"expected": "2", "extracted": "1"})),
                Rollout(
                    "sample", 0, complete, (turn,), RubricOutput(0, breakdown={"expected": "2", "extracted": None})
                ),
            ),
        ),
        RolloutGroup("second", "sample", (Rollout("sample", 0, complete, (turn,), RubricOutput(1)),)),
    ]

    reward = reward_scalars(summarize_rollout_groups(groups))
    assert reward["reward/zero_variance_groups"] == 2
    assert reward["reward/multi_scored_groups"] == 1
    assert reward["reward/multi_scored_zero_variance_groups"] == 1
    assert reward["reward/multi_scored_zero_variance_ratio"] == 1.0
    assert reward["reward/answer_extraction_observed"] == 2
    assert reward["reward/answer_extracted"] == 1
    assert reward["reward/answer_extracted_ratio"] == 0.5


def test_rank_local_zero_ulp_tokens_do_not_poison_covered_statistics():
    key = "diagnostics/logprob_ulp"
    active = {
        "count": 3,
        "ulp": {"mean": 5.0, "p99": 8.0},
        "importance_ratio": {"nonfinite_count": 0},
        "sequence": {
            "count": 2,
            "geometric_mask_shadow": {"rejected_count": 1},
        },
    }
    metrics = combine_rank_metrics([{key: active}, {key: {"count": 0}}])
    assert train_scalars(metrics) == train_scalars(combine_rank_metrics([{key: active}]))

    missing = train_scalars(combine_rank_metrics([{key: active}, {}]))
    assert missing == {"train/missing_count": 1, "train/nonfinite_count": 0}

    unobserved = train_scalars(combine_rank_metrics([{key: active}, {key: {"count": 1}}]))
    assert unobserved["train/ulp_tokens"] == 4
    assert "train/ulp_mean" not in unobserved
    assert "train/seq_count" not in unobserved


def test_rollout_signal_omits_ratios_without_an_observed_denominator():
    group = RolloutGroup("group", "sample", (Rollout("sample", 0, RolloutStatus.ERROR_INFRA, ()),))
    summary = summarize_rollout_groups([group])
    rollout = rollout_scalars(summary, status_counts=None, optimizer_updated=False, policy_age=0)
    reward = reward_scalars(summary)

    assert rollout["rollout/policy_age"] == 0
    assert rollout["rollout/optimizer_updated"] == 0
    assert rollout["rollout/sampled_trajectories"] == 0
    assert rollout["rollout/status_error_infra"] == 1
    assert "rollout/trajectory_tokens_p50" not in rollout
    assert "rollout/completed_eligible_ratio" not in rollout
    assert reward["reward/score_eligible"] == 0
    assert reward["reward/scored_eligible"] == 0
    assert "reward/scored_eligible_ratio" not in reward
    assert "reward/answer_extracted_ratio" not in reward


def test_draw_token_totals_include_truncation_and_flat_rewards_across_turns():
    group = RolloutGroup(
        "group",
        "sample",
        (
            Rollout("sample", 0, RolloutStatus.COMPLETED, (_turn((1,), wall_time_ms=0.0),), RubricOutput(0)),
            Rollout(
                "sample",
                0,
                RolloutStatus.COMPLETED,
                (_turn((2, 3), wall_time_ms=10.5), _turn((4,), wall_time_ms=100.0)),
                RubricOutput(0),
            ),
            Rollout(
                "sample",
                0,
                RolloutStatus.TRUNCATED_MAX_LENGTH,
                (_turn((5,), wall_time_ms=50.0), _turn((6, 7, 8, 9), "length", wall_time_ms=500.5)),
                RubricOutput(0),
            ),
            Rollout("sample", 0, RolloutStatus.ERROR_INFRA, ()),
        ),
    )
    summary = summarize_rollout_groups([group])
    assert summary["rewards"]["zero_variance_groups"] == 1
    assert summary["signals"]["num_turns"] == 3
    assert summary["generated_tokens"] == 9
    assert summary["stop_generated_tokens"] == 5
    assert summary["request_latency_ms"] == {"expected_count": 5, "observed_count": 5, "p99": 500.5, "max": 500.5}


@pytest.mark.parametrize(
    "changes",
    [
        {"wall_time_ms": None},
        {"wall_time_ms": True},
        {"wall_time_ms": -1.0},
        {"wall_time_ms": float("nan")},
        {"wall_time_ms": float("inf")},
        {"num_behavior_calls": 2},
        {"behavior_request_ids": ("one", "two")},
    ],
)
def test_draw_tail_requires_every_retained_completion_to_have_one_real_clock(changes):
    missing = _turn((1,), wall_time_ms=500.0)
    missing = replace(missing, completion=replace(missing.completion, **changes))
    group = RolloutGroup(
        "group",
        "sample",
        (Rollout("sample", 0, RolloutStatus.COMPLETED, (_turn((2,), wall_time_ms=0.0), missing)),),
    )
    summary = summarize_rollout_groups([group])
    assert summary["generated_tokens"] == 2
    assert summary["stop_generated_tokens"] == 2
    assert summary["request_latency_ms"] == {"expected_count": 2, "observed_count": 1, "p99": None, "max": None}


def test_draw_latency_distinguishes_empty_and_nearest_rank_p99():
    empty = summarize_rollout_groups([])
    assert empty["generated_tokens"] == empty["stop_generated_tokens"] == 0
    assert empty["request_latency_ms"] == {"expected_count": 0, "observed_count": 0, "p99": None, "max": None}
    turns = tuple(_turn((1,), wall_time_ms=float(value)) for value in range(100))
    group = RolloutGroup("group", "sample", (Rollout("sample", 0, RolloutStatus.COMPLETED, turns),))
    assert summarize_rollout_groups([group])["request_latency_ms"] == {
        "expected_count": 100,
        "observed_count": 100,
        "p99": 98.0,
        "max": 99.0,
    }


@pytest.mark.parametrize("status", [
    RolloutStatus.TRUNCATED_MAX_LENGTH,
    RolloutStatus.TRUNCATED_MAX_TURNS,
    RolloutStatus.TRUNCATED_PROMPT_TOO_LONG,
])
def test_cutoff_status_without_length_is_unavailable_even_with_reward(status):
    cut = Rollout("s", 0, status, (_turn((1,)),), RubricOutput(1, success=True))
    assert status.is_truncated and cut.is_truncated
    summary = summarize_rollout_groups([RolloutGroup("g", "s", (cut,))])
    assert summary["num_rollouts"] == summary["num_groups"] == 1
    assert summary["eligible_rollouts"] == summary["eligible_groups"] == 0
    assert summary["truncated"] == {"count": 1, "ratio": 1.0}
    assert summary["rewards"] == {"mean": None, "std": None, "per_group": [], "zero_variance_groups": 0}
    assert summary["pass_at_k"] == {}
    assert summary["success"] == {"known": 0, "unknown": 0, "coverage": None, "rate": None}
    assert summary["signals"]["accepted_trajectories"] == summary["signals"]["num_turns"] == 0
    assert summary["empty_text"]["ratio"] is summary["duplicate_rollouts"]["ratio"] is None
    assert summary["response_tokens"]["mean"] is None


def test_early_length_discards_entire_trajectory_before_grouping_and_preserves_cost():
    from titaninfra.rl.diagnostics.rollouts import rollout_json_records

    zero = Rollout("s", 0, RolloutStatus.COMPLETED, (_turn((1,)),), RubricOutput(0, success=False),
                   block_observed=True, tool_events=("failure",))
    cut = replace(zero, turns=(_turn((2, 3), "length"), _turn((4, 5, 6))), reward=RubricOutput(1, success=True),
                  tool_events=("success",))
    assert cut.is_truncated and not zero.is_truncated
    assert not RolloutStatus.FIRST_PROMPT_TOO_LONG.is_truncated
    groups = [RolloutGroup("a", "s", (cut,)), RolloutGroup("b", "s", (cut, zero))]
    records = rollout_json_records(groups)
    summary = summarize_rollout_groups(groups)
    assert rollout_json_records(groups) == records and len(records) == 5
    assert summary["truncated"] == {"count": 2, "ratio": 2 / 3}
    assert summary["eligible_rollouts"] == summary["eligible_groups"] == 1
    assert summary["rewards"]["per_group"] == [
        dict(group_id="b", sample_id="s", num_rollouts=1, num_rewards=1, rewards=[0], mean=0.0, std=0.0)
    ]
    assert summary["rewards"]["mean"] == summary["success"]["rate"] == 0
    assert summary["pass_at_k"] == {"1": 0.0}
    assert summary["signals"]["trajectory_tokens"]["p99"] == summary["response_tokens"]["max"] == 1
    assert summary["block_metrics"]["tools/observed_rollouts"] == 1
    assert summary["block_metrics"]["tools/execution_success_rate"] == 0
    assert summary["generated_tokens"] == 11 and summary["stop_generated_tokens"] == 7
    assert summary["finish_reasons"] == {"length": 2, "stop": 3}
