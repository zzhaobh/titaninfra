"""Offline admission accounting over the same linear draws as Lance replay."""

import json
from dataclasses import replace

import pytest

from titaninfra.diagnostics.source_acceptance import source_acceptance
from titaninfra.rl.diagnostics.lance_records import LanceDraw
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, RubricOutput, Turn


def _answer(sample, request, score, *, length=2, version=2, scales=()):
    completion = Completion(
        (9,) * length,
        (-0.25,) * length,
        "stop",
        version,
        {"role": "assistant", "content": "private-response"},
        request,
    )
    turn = Turn(completion, (1,) * length, token_scales=scales)
    return Rollout(sample, version, RolloutStatus.COMPLETED, (turn,), RubricOutput(score))


def _draw():
    left = _answer("secret-a", "first", 0, scales=(0, 1))
    right = _answer("secret-a", "second", 1)
    last = _answer("secret-a", "last", 123)
    stop = last.turns[0]
    early = replace(stop, completion=replace(stop.completion, request_id="early", finish_reason="length"))
    group = RolloutGroup("secret-group", "secret-a", (left, right, replace(last, turns=(early, stop))))
    slow = RolloutGroup(
        "secret-flat",
        "secret-b",
        tuple(_answer("secret-b", f"old-{i}", 0, length=129, version=1) for i in range(3)),
    )
    admitted = replace(group, advantages=(-1.0, 1.0, None))
    return LanceDraw(
        step=1,
        groups=(group, slow),
        admitted=(admitted,),
        rejections=None,
        drawn_groups=2,
        committed=True,
        committed_version=3,
        optimizer_updated=True,
    )


def _event(draw):
    return {
        "event": "rl_step",
        "rl/step_serial": draw.step - 1,
        "state": "committed",
        "committed_version": draw.committed_version,
        "optimizer_updated": True,
        "admission": {"accepted": 2},
        "rollout_metrics": {
            "groups": [
                {"group_id": g.group_id, "sample_id": g.sample_id, "num_rollouts": len(g.rollouts)} for g in draw.groups
            ]
        },
        "training_metrics": {
            "batch/num_loss_tokens": [3, 3],
            "batch/loss_tokens_by_policy_age": [{"0": 3}, {"0": 3}],
        },
        "phase_seconds": {"total_step": 4.5},
    }


def test_mixed_sources_preserve_masks_real_zero_and_whole_trajectory_exclusion():
    draw = _draw()
    result = source_acceptance(
        [draw],
        source_by_sample={"secret-a": "short", "secret-b": "long"},
        requested_shares={"short": 0.25, "long": 0.5, "absent": 0.25},
        metrics=[_event(draw)],
    )
    assert result["updates"] == result["denominator_checked_updates"] == 1
    assert result["step_seconds"] == 4.5
    assert result["unmapped_sample_count"] == 0
    assert "secret-" not in json.dumps(result) and "private-response" not in json.dumps(result)
    total = result["total"]
    assert (total["attempted_groups"], total["eligible_groups"], total["committed_groups"]) == (2, 2, 1)
    assert (total["attempted_trajectories"], total["eligible_trajectories"], total["committed_trajectories"]) == (
        6,
        5,
        2,
    )
    assert total["generated_tokens"] == 8 + 3 * 129
    assert total["truncated_generated_tokens"] == 4 and total["truncation_rate"] == 1 / 6
    assert total["effective_tokens"] == 3 and total["reward_mean"] == 1 / 5
    assert total["scored_trajectories"] == 5
    assert total["cohorts"]["policy_age"]["1"]["committed_share"] == 0
    assert total["cohorts"]["policy_age"]["0"]["eligible_share"] == 2 / 5
    for axis in ("prompt_tokens", "response_tokens"):
        assert total["cohorts"][axis]["up_to_128"]["committed_share"] == 1
        assert total["cohorts"][axis]["up_to_512"]["commit_rate"] == 0
    short = result["sources"]["short"]
    assert (short["requested_prompt_share"], short["attempted_group_share"], short["committed_group_share"]) == (
        0.25,
        0.5,
        1,
    )
    assert result["sources"]["long"]["reward_mean"] == 0
    assert result["sources"]["absent"]["reward_mean"] is None


def test_all_cut_and_failed_selection_do_not_consume_training_denominators():
    draw = _draw()
    raw = draw.groups[0]
    cutoff = replace(raw.rollouts[0], status=RolloutStatus.TRUNCATED_MAX_TURNS)
    group = replace(raw, rollouts=(cutoff, raw.rollouts[2]))
    empty = replace(draw, groups=(group,), admitted=(), optimizer_updated=False, committed_version=2)
    result = source_acceptance([empty], source_by_sample={})
    assert result["unobserved_groups"] == result["unmapped_sample_count"] == 1
    unknown = result["sources"]["<unmapped>"]
    assert unknown["attempted_groups"] == 2 and unknown["eligible_groups"] == 0
    assert unknown["reward_mean"] is None and unknown["truncation_rate"] == 1
    assert unknown["generated_tokens"] == unknown["truncated_generated_tokens"] == 6
    assert unknown["requested_prompt_share"] is None and unknown["committed_group_share"] is None
    assert unknown["cohorts"]["policy_age"] == {}
    failed = replace(draw, committed=False, optimizer_updated=False, committed_version=2)
    result = source_acceptance([failed], source_by_sample={})
    assert result["step_seconds"] is None and result["updates"] == 0
    assert result["total"]["effective_tokens"] == 0
    assert result["total"]["cohorts"]["policy_age"]["unknown"]["eligible"] == 5


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("batch/num_loss_tokens", [3, 4]),
        ("batch/num_loss_tokens", [6, 6]),
        ("batch/loss_tokens_by_policy_age", [{"0": 3}, {"1": 3}]),
    ],
)
def test_replicated_global_denominators_must_agree(key, bad):
    draw = _draw()
    event = _event(draw)
    event["training_metrics"][key] = bad
    with pytest.raises(ValueError, match="denominator"):
        source_acceptance([draw], source_by_sample={}, metrics=[event])


def test_reject_swapped_trajectories_duplicate_draw_and_unbound_receipts():
    draw = _draw()
    selected = draw.admitted[0]
    swapped = replace(selected, rollouts=(selected.rollouts[1], selected.rollouts[0], selected.rollouts[2]))
    with pytest.raises(ValueError, match="Admitted"):
        source_acceptance([replace(draw, admitted=(swapped,))], source_by_sample={})
    with pytest.raises(ValueError, match="Duplicate draw"):
        source_acceptance([draw, draw], source_by_sample={})
    event = _event(draw)
    event["rollout_metrics"]["groups"][0]["sample_id"] = "unrelated"
    with pytest.raises(ValueError, match="prompts"):
        source_acceptance([draw], source_by_sample={}, metrics=[event])
    with pytest.raises(ValueError, match="shares"):
        source_acceptance([draw], source_by_sample={}, requested_shares={"one": 0.25})


def test_cut_slots_and_packed_denominators_are_independently_checked():
    draw = _draw()
    event = _event(draw)
    event["rollout_metrics"]["eligible_rollouts"] = 6
    with pytest.raises(ValueError, match="Rollout denominator"):
        source_acceptance([draw], source_by_sample={}, metrics=[event])
    bad = replace(draw, columns=({"tokens": 3, "global_tokens": 4},))
    with pytest.raises(ValueError, match="Packed column"):
        source_acceptance([bad], source_by_sample={})
    event = _event(draw)
    event["admission"]["accepted"] = 3
    with pytest.raises(ValueError, match="trajectory count"):
        source_acceptance([draw], source_by_sample={}, metrics=[event])
