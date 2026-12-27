"""Paired prompt metrics must keep the raw roster and drop entire truncated trajectories."""

import copy
import json

import pytest

from titaninfra.rl.diagnostics.rollouts import paired_prompt_metrics, pairing_records, rollout_json_records
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, RubricOutput, Turn


def trajectory(sample, name, reward, *reasons, status=RolloutStatus.COMPLETED):
    turns = tuple(
        Turn(
            prompt_token_ids=(1,),
            completion=Completion(
                request_id=f"{name}-turn-{i}",
                token_ids=(i + 2,),
                behavior_logprobs=(-0.1,),
                finish_reason=reason,
                policy_version=0,
                message={"role": "assistant", "content": "ok"},
            ),
        )
        for i, reason in enumerate(reasons)
    )
    return Rollout(
        sample_id=sample,
        policy_version=0,
        status=status,
        turns=turns,
        reward=None if reward is None else RubricOutput(reward=reward, success=reward > 0),
    )


def group(*rollouts):
    sample = rollouts[0].sample_id
    return RolloutGroup(group_id="g-" + sample, sample_id=sample, rollouts=rollouts)


@pytest.mark.parametrize("emit", [pairing_records, rollout_json_records])
def test_pair_excludes_whole_trajectory_before_scoring_or_comparing_tokens(emit):
    before = emit(
        [
            group(
                trajectory("s", "cut", 17.0, "stop", "length", "stop"), trajectory("s", "valid", 0.0, "stop")
            ),
            group(trajectory("omit", "good", 1.0, "stop")),
            group(trajectory("omit2", "long", 9.0, "length")),
            group(trajectory("free", "unscored", None, "stop")),
        ]
    )
    after = emit(
        [
            group(trajectory("s", "other", 1.0, "stop")),
            group(trajectory("omit", "long", 4.0, "length", "stop")),
            group(trajectory("omit2", "good", 0.0, "stop")),
            group(trajectory("free", "unscored", None, "stop")),
        ]
    )
    original = copy.deepcopy((before, after))
    m = paired_prompt_metrics(before, after)
    assert (before, after) == original
    assert m["sample_ids"] == ["free", "s"] and m["num_samples"] == 2
    assert m["num_reward_samples"] == 1
    assert (
        m["reward_mean"]
        == m["accuracy"]
        == {"previous_mean": 0.0, "current_mean": 1.0, "mean_delta": 1.0, "per_sample_delta": {"s": 1.0}}
    )
    assert m["bootstrap_ci"]["lower"] == m["bootstrap_ci"]["upper"] == 1.0
    assert m["reward_transitions"] == {"improved": 1, "regressed": 0, "tied": 0}
    assert m["task_success"]["scored_previous"] == m["task_success"]["scored_current"] == 1
    assert m["task_success"]["mean_delta"] == 1.0
    assert m["identical_token_sequences"] == {"count": 2, "num_samples": 2, "ratio": 1.0}
    json.dumps(m, allow_nan=False)


@pytest.mark.parametrize(
    "status",
    [
        RolloutStatus.TRUNCATED_MAX_LENGTH,
        RolloutStatus.TRUNCATED_MAX_TURNS,
        RolloutStatus.TRUNCATED_PROMPT_TOO_LONG,
    ],
)
def test_no_joint_eligible_prompt_reports_unavailable(status):
    cut = group(
        trajectory(
            "s",
            "a",
            0.0,
            *(() if status is RolloutStatus.TRUNCATED_PROMPT_TOO_LONG else ("stop",)),
            status=status,
        )
    )
    good = group(trajectory("s", "b", 0.0, "stop"))
    for previous, current in ((good, cut), (cut, cut), (cut, good)):
        m = paired_prompt_metrics(pairing_records([previous]), rollout_json_records([current]))
        assert m["num_samples"] == m["num_reward_samples"] == 0 and m["sample_ids"] == []
        for key in ("reward_mean", "accuracy", "task_success"):
            assert m[key]["mean_delta"] is None and m[key]["per_sample_delta"] == {}
        assert m["task_success"]["coverage_previous"] is m["task_success"]["coverage_current"] is None
        assert m["bootstrap_ci"]["lower"] is m["bootstrap_ci"]["upper"] is None
        assert m["identical_token_sequences"] == {"count": 0, "num_samples": 0, "ratio": None}


def test_truncation_does_not_hide_raw_mismatch_or_invalid_repeated_rewards():
    raw = rollout_json_records([group(trajectory("s", "a", 0.0, "stop", "length"))])
    with pytest.raises(ValueError, match="sample_id"):
        paired_prompt_metrics(raw, [])
    for reward in (True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="reward"):
            paired_prompt_metrics(raw, [raw[0], raw[1] | {"reward": reward}])
    for key in ("reward", "completion_token_ids", "finish_reason", "status", "request_id", "turn_index"):
        bad = copy.deepcopy(raw)
        del bad[1][key]
        with pytest.raises(ValueError, match=key):
            paired_prompt_metrics(raw, bad)


def test_turn_boundaries_survive_distinct_requests_and_legacy_id_fallback():
    raw = rollout_json_records([group(trajectory("s", "first", 1.0, "stop", "length"))])
    raw[1]["request_id"] = "unrelated"
    assert paired_prompt_metrics(raw, raw)["num_samples"] == 0
    with pytest.raises(ValueError, match="turn_index"):
        paired_prompt_metrics(raw, raw[1:])
    compact = [{k: v for k, v in row.items() if k not in ("group_id", "turn_index")} for row in raw]
    for row in compact:
        row["rollout_id"] = "explicit"
    assert paired_prompt_metrics(compact, compact)["num_samples"] == 0
    compact[1]["request_id"] = "first-turn-1"
    for row in compact:
        row["rollout_id"] = None
    assert paired_prompt_metrics(compact, compact)["num_samples"] == 0
