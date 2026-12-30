"""CPU reference over native Mini GRPO parity, admission and shifted masks."""

import json
import math
import sys
from dataclasses import replace

import pytest
import torch

from titaninfra.config import RolloutParityConfig
from titaninfra.diagnostics.mini_image_precision import main, mini_image_precision
from titaninfra.rl.diagnostics.lance_records import LanceDraw
from titaninfra.rl.diagnostics.logprob_ulp import logprob_ulp_metrics
from titaninfra.rl.diagnostics.parity import check_parity
from titaninfra.rl.diagnostics.response_origin import PackedResponseSpan
from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups
from titaninfra.rl.diagnostics.train_metrics import combine_rank_metrics
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, RubricOutput, Turn

_CLIP = "loss/ratio_clipped_frac"
_ULP = "diagnostics/logprob_ulp"


def _draw(version=2):
    def sibling(uid, score, scales=()):
        action = Completion((9, 10), (-2.0, -2.0), "stop", version, {"role": "assistant", "content": "private"}, uid)
        turn = Turn(action, (1, 2), token_scales=scales)
        return Rollout("private-sample", version, RolloutStatus.COMPLETED, (turn,), RubricOutput(score))

    left = sibling("private-zero", 0, scales=(0, 1))
    right = sibling("private-one", 1)
    cut = sibling("private-cut", 1)
    turn = cut.turns[0]
    early = replace(turn, completion=replace(turn.completion, request_id="private-early", finish_reason="length"))
    group = RolloutGroup("private-group", "private-sample", (left, right, replace(cut, turns=(early, turn))))
    return LanceDraw(
        step=1,
        groups=(group,),
        admitted=(replace(group, advantages=(-1.0, 1.0, None)),),
        rejections=None,
        drawn_groups=1,
        committed=True,
        committed_version=version + 1,
        optimizer_updated=True,
    )


def _event(*, version=3, serial=0, gaps=((0.125,), (0.0, 0.0), ()), mode="report"):
    total = sum(map(len, gaps))
    ranks = []
    for local in gaps:
        behavior = torch.tensor([float("nan"), *([-2.0] * len(local))], dtype=torch.float32)
        trainer = behavior + torch.tensor([0.0, *local], dtype=torch.float32)
        mask = torch.tensor([False, *([True] * len(local))])
        if local:
            rank = check_parity(
                RolloutParityConfig(mode=mode),
                trainer,
                behavior,
                mask,
                response_spans=[PackedResponseSpan(1, len(mask), "private-request", behavior_version=version - 1)],
            )
        else:
            rank = logprob_ulp_metrics(trainer, behavior, mask)
        rank["global_count"] = total
        ranks.append(
            {
                _ULP: rank,
                "batch/num_loss_tokens": total,
                "batch/loss_tokens_by_policy_age": {"0": total},
                _CLIP: sum(not 0.8 <= math.exp(x) <= 1.2 for x in local) / total,
                "prenormalized_metric_keys": [_CLIP],
            }
        )
    return {
        "event": "rl_step",
        "run_id": "private-run",
        "attempt": 1,
        "rl/step_serial": serial,
        "state": "committed",
        "optimizer_updated": True,
        "error": None,
        "committed_version": version,
        "admission": {"accepted": 2, "excluded": 1, "pending": 0},
        "rollout_metrics": summarize_rollout_groups(_draw(version - 1).groups, accepted_trajectories=2),
        "training_metrics": combine_rank_metrics(ranks),
    }


def _empty():
    row = _event()
    group = _draw().groups[0]
    cut = replace(group, rollouts=(group.rollouts[-1],))
    row.update(
        optimizer_updated=False,
        admission={"accepted": 0, "excluded": 1, "pending": 0},
        rollout_metrics=summarize_rollout_groups([cut], accepted_trajectories=0),
        training_metrics=None,
    )
    row["rl/step_serial"] = 1
    return row


def test_native_report_and_lance_exclude_entire_cut_and_retain_zero_reward_and_empty_rank():
    report = mini_image_precision([_event()], trainer_ranks=3, draws=[_draw()])
    assert "private" not in json.dumps(report, allow_nan=False)
    assert report["mask_evidence"] == "lance_replay"
    assert report["truncation_rate"] == 1 / 3
    assert report["generated_tokens"] == 8 and report["truncated_generated_tokens"] == 4
    step = report["steps"][0]
    assert step["rank_tokens"] == [1, 2, 0]
    assert (
        step["recorded_limit_failures"]
        == step["strict_native_rank_failures"]
        == {"0": ["max_mean_abs_diff", "max_exceed_fraction"]}
    )
    p = report["precision"]
    assert p["routine_reference"] == "pass" and p["count"] == 3
    assert p["mae"] == pytest.approx(0.125 / 3)
    assert p["over_0_1"] == 1 and p["over_0_1_fraction"] == 1 / 3
    assert p["mean_excess"] == p["max_excess"] == pytest.approx(0.025)
    assert p["ratio_clipped_fraction"] == 0.0


def test_pool_ratio_moments_and_observed_clips_by_valid_actions_not_rank_or_draw():
    report = mini_image_precision(
        [_event(), _empty(), _event(version=4, serial=2, gaps=((0.25, 0.25), (0.0, 0.0), ()))],
        trainer_ranks=3,
    )
    assert report["draws"] == 3 and report["updates"] == 2
    assert report["steps"][1]["precision"] is None
    assert report["mask_evidence"] == "native_summary" and report["truncated_generated_tokens"] is None
    deltas = [0.125, 0, 0, 0.25, 0.25, 0, 0]
    weights = [math.exp(d) for d in deltas]
    p = report["precision"]
    assert p["count"] == 7 and p["mae"] == pytest.approx(sum(deltas) / 7)
    assert p["ratio_clipped_fraction"] == pytest.approx(2 / 7)
    assert p["kl_k3_mean"] == pytest.approx(sum(math.expm1(d) - d for d in deltas) / 7)
    assert p["pooled_ess_fraction"] == pytest.approx(sum(weights) ** 2 / (7 * sum(x * x for x in weights)))
    assert p["mean_excess"] == pytest.approx((0.025 + 2 * 0.15) / 3)
    assert p["max_excess"] == pytest.approx(0.15)


def test_missing_ratio_clip_is_not_shadow_clip_or_zero():
    row = _event(mode="native", gaps=((0.0,), (0.0, 0.0), ()))
    ranks = row["training_metrics"]["per_rank"]
    for rank in ranks:
        del rank[_CLIP]
        rank["prenormalized_metric_keys"] = []
    row["training_metrics"] = combine_rank_metrics(ranks)
    report = mini_image_precision([row], trainer_ranks=3)
    assert report["precision"]["ratio_clipped_fraction"] is None
    assert report["steps"][0]["strict_native_rank_failures"] == {}
    assert mini_image_precision([_empty()], trainer_ranks=3)["precision"] is None


@pytest.mark.parametrize("fault", ["origin", "age", "partial", "global", "denominator", "ratio", "missing", "nan"])
def test_bad_native_coverage_cannot_be_downgraded_to_precision_warning(fault):
    row = _event()
    ranks = row["training_metrics"]["per_rank"]
    rank = ranks[0][_ULP]
    if fault == "origin":
        rank["parity"]["numeric_drift_by_behavior_version"] = {"1": {"count": 1}}
    elif fault == "age":
        ranks[0]["batch/loss_tokens_by_policy_age"] = {"1": 3}
    elif fault == "partial":
        ranks.pop()
    elif fault == "global":
        rank["global_count"] = 2
    elif fault == "denominator":
        ranks[0]["batch/num_loss_tokens"] = 4
    elif fault == "ratio":
        rank["importance_ratio"]["nonfinite_count"] = 1
    elif fault == "missing":
        del rank["parity"]["native_limit_failures"]
    else:
        rank["abs_diff"]["mean"] = float("nan")
    row["training_metrics"] = combine_rank_metrics(ranks)
    with pytest.raises(ValueError):
        mini_image_precision([row], trainer_ranks=3)


def test_lance_mask_recheck_detects_internally_consistent_extra_tokens_and_unsafe_admission():
    row = _event(gaps=((0.125, 0.0), (0.0, 0.0), ()))
    with pytest.raises(ValueError, match="denominator|batch/num_loss_tokens"):
        mini_image_precision([row], trainer_ranks=3, draws=[_draw()])
    row["rollout_metrics"]["truncated"]["count"] = 2
    with pytest.raises(ValueError, match="truncation"):
        mini_image_precision([row], trainer_ranks=3)


def test_lance_column_counts_are_checked_by_rank_even_if_global_counts_match():
    draw = replace(
        _draw(),
        columns=tuple({"rank": index, "global_tokens": 3, "tokens": count} for index, count in enumerate((2, 1, 0))),
    )
    with pytest.raises(ValueError, match="packed columns"):
        mini_image_precision([_event()], trainer_ranks=3, draws=[draw])


def test_no_pooling_a_failed_commit_or_wrong_policy_version():
    with pytest.raises(ValueError, match="consecutive committed"):
        mini_image_precision([dict(_event(), state="failed")], trainer_ranks=3)
    with pytest.raises(ValueError, match="consecutive committed"):
        mini_image_precision([_event(), _event(serial=1)], trainer_ranks=3)


def test_journal_and_manifest_cli_agree(tmp_path, capsys, monkeypatch):
    row = _event()
    event = tmp_path / "metrics.jsonl"
    event.write_text(json.dumps({"event": "rl_evaluation"}) + "\n" + json.dumps(row) + "\n")
    manifest = tmp_path / "manifest.json"
    record = {k: v for k, v in row.items() if k not in ("event", "rl/step_serial", "admission", "attempt", "run_id")}
    manifest.write_text(json.dumps({"step_results": [dict(record, index=0, **row["admission"])]}))
    outputs = []
    for opt, path in (("--manifest", manifest), ("--metrics", event)):
        monkeypatch.setattr(sys, "argv", ["precision", opt, str(path), "--trainer-ranks", "3"])
        main()
        outputs.append(json.loads(capsys.readouterr().out))
    assert outputs[0] == outputs[1]
