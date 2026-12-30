"""Exercise the production selector, placement, Grain rollover and scalar window."""

import json
from dataclasses import replace

import pytest
import torch

from tests.test_grain_plan import plan, stream
from titaninfra.data.grain_exposure import grain_exposure
from titaninfra.data.mix_preview import preview_grain
from titaninfra.data.stream_exposure import StreamExposure, exposure_report, format_exposure_report
from titaninfra.monitoring.stream_loss import StreamLossWindow


@pytest.mark.parametrize("unit", [None, "input_tokens"])
def test_preview_uses_private_cursor_and_places_the_same_spans(tmp_path, unit):
    a = stream(tmp_path, ["abcde"] * 5, "a", proportion=0.5, pack_strategy="no_pack")
    b = stream(tmp_path, ["", *(["abc"] * 8)], "b", proportion=0.5, pack_strategy="no_pack")
    source = plan([a, b], 4, 8, steps=2, mix_unit=unit, lookahead=1)
    initial = source.snapshot()
    reports = [preview_grain(lambda: source, steps=2, dp=dp) for dp in (1, 2, 8, 64)]
    assert source.snapshot() == initial and source.pending is None
    digests = []
    for _ in range(2):
        update = source.advance()
        digests.append(update.digest)
        source.ack(update)
    for dp, report in zip((1, 2, 8, 64), reports, strict=True):
        assert report["mix_unit"] == (unit or "input_tokens")
        assert report["step_digests"] == digests and not report["blocked"]
        assert sum(report["rank_inputs"]) == 16
        assert report["padding_tokens"] == 8
        slots = 2 * dp * ((3 + dp - 1) // dp)
        assert report["dummy_fraction"] == (slots - 6) / slots
        assert report["max_rank_over_mean"] == max(report["rank_inputs"]) * dp / 16
        long, short = (report["streams"][sid] for sid in ("a", "b"))
        assert long["row_share"] == 1 / 3
        assert long["input_share"] == short["loss_share"] == short["requested_share"] == 0.5
        assert short["exclusions"] == {"empty": 1} and short["files"] == 1
        assert report["data_epochs"] == {"a": 2 / 5, "b": 5 / 9}
        assert report["warnings"] == []
        json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="fresh planner"):
        preview_grain(lambda: source, steps=1, dp=1)


def test_preview_preserves_the_effective_legacy_unit_at_step_zero(tmp_path):
    streams = [stream(tmp_path, ["abc"] * 4, sid, proportion=0.5, pack_strategy="no_pack") for sid in ("a", "b")]
    original = plan(streams, 2, 4, steps=1, mix_unit="row")
    cursor = original.snapshot()
    assert "mix_unit" not in cursor
    report = preview_grain(lambda: plan(streams, 2, 4, steps=1, snapshot=cursor), steps=1, dp=2)
    assert report["mix_unit"] == "row"
    assert report["step_digests"] == [original.advance().digest]


def test_historical_supervision_cursor_keeps_counts_but_has_no_current_mix_target(tmp_path):
    streams = [stream(tmp_path, ["abc"] * 4, sid, proportion=0.5, pack_strategy="no_pack") for sid in ("a", "b")]
    legacy = plan(streams, 2, 4, steps=1, saved_mix_unit="loss_tokens").snapshot()
    source = plan(streams, 2, 4, steps=1, snapshot=legacy)
    with pytest.raises(ValueError, match="mix_unit=.*loss_tokens"):
        preview_grain(lambda: source, steps=1, dp=2)
    assert source.kernel.cursor.step == 0 and source.snapshot() == legacy
    source.ack(source.advance())
    assert source.snapshot()["mix_unit"] == "loss_tokens"
    report = exposure_report(grain_exposure(source), steps=1, completed_steps=1)
    for item in report["streams"].values():
        assert item["loss_tokens"] == item["input_tokens"] == 2
        assert item["loss_share"] == item["input_share"] == 0.5
        assert item["mix_deviation_pp"] is None


def test_shortfall_retains_committed_work_and_token_rebase(tmp_path):
    a = stream(tmp_path, ["abc"], "a", proportion=0.5, pack_strategy="no_pack")
    b = stream(tmp_path, ["xyz"] * 4, "b", proportion=0.5, pack_strategy="no_pack")
    report = preview_grain(lambda: plan([a, b], 2, 4, steps=3, mix_unit="input_tokens"), steps=3, dp=2)
    assert report["steps"] == 2 and report["blocked"]
    assert any("unattainable" in warning for warning in report["warnings"])
    first, second = report["streams"].values()
    assert first["first_exhaustion"]["step"] == 1 and first["first_rebase"]["step"] == 2
    assert first["rows"] == 1 and second["rows"] == 3
    assert first["input_share"] == 0.25 and not second["reused_documents"]
    assert (first["mix_deviation_pp"], second["mix_deviation_pp"]) == (-25, 25)


def test_all_filtered_attempt_leaves_cursor_and_shares_empty(tmp_path):
    a = stream(tmp_path, [""], proportion=1.0, pack_strategy="no_pack")
    report = preview_grain(lambda: plan([a], 3, 2, steps=1), steps=1, dp=2)
    assert report["steps"] == 0 and report["blocked"]
    assert report["dummy_fraction"] is None and report["data_epochs"] == {"a": 0}
    item = report["streams"]["a"]
    assert item["uncommitted_exclusions"] == {"empty": 1} and not item["exclusions"]
    assert item["input_share"] is None and item["loss_share"] is None


@pytest.mark.parametrize("mixed", [False, True])
def test_repeated_source_is_not_a_split_continuation(tmp_path, mixed):
    a = stream(tmp_path, ["abcdefghij"], proportion=0.5 if mixed else 1.0, pack_strategy="hard_truncate")
    sources = [a]
    if mixed:
        sources.append(stream(tmp_path, ["xxxxx"] * 10, "b", proportion=0.5, pack_strategy="hard_truncate"))
    steps = 6 if mixed else 3
    report = preview_grain(lambda: plan(sources, 4, 4, steps=steps, mode="infinite"), steps=steps, dp=1)
    assert report["mix_unit"] == ("input_tokens" if mixed else "row")
    assert report["steps"] == steps and not report["blocked"]
    assert report["streams"]["a"]["reused_documents"] == 1
    assert report["data_epochs"]["a"] == 1.0
    if mixed:
        assert report["data_epochs"]["b"] == 0.3
        for item in report["streams"].values():
            assert item["input_tokens"] == item["loss_tokens"] == 12
            assert item["mix_deviation_pp"] == 0 and "first_rebase" not in item


def test_finite_quota_counts_only_committed_admitted_record_epochs(tmp_path):
    a = stream(tmp_path, ["abc", "", "xyz"], repeat=1.5, pack_strategy="no_pack")
    report = preview_grain(lambda: plan([a], 3, 2), steps=8, dp=1)
    assert report["mix_unit"] == "row"
    assert report["steps"] == 3 and report["data_epochs"] == {"a": 1.5}
    item = report["streams"]["a"]
    assert item["requested_share"] is None and item["reused_documents"] == 1
    assert item["exclusions"] == {"empty": 1}


def test_record_preview_uses_delivery_order_and_checks_the_physical_mesh(tmp_path):
    source = stream(tmp_path, ["ab", "abc", "abcde", "abcd"], pack_strategy="no_pack")
    planner = plan([source], 4, 16, steps=2, mode="infinite", budget_policy="cumulative")
    report = preview_grain(lambda: planner, steps=1, dp=2, local_batch_size=2)
    assert report["rank_inputs"] == [3, 7]
    assert report["data_epochs"] == {"a": 1.0}
    assert not planner.kernel.cursor.step
    accumulated = preview_grain(lambda: planner, steps=1, dp=2, local_batch_size=1)
    assert accumulated["rank_inputs"] == [5, 5]
    assert accumulated["step_digests"] == report["step_digests"]
    assert not planner.kernel.cursor.step
    with pytest.raises(ValueError, match="divisible"):
        preview_grain(lambda: planner, steps=1, dp=3, local_batch_size=1)


@pytest.mark.parametrize(("quota", "selected"), [({"choose": 1}, 1), ({"repeat": 1.5}, 3)])
def test_quota_preview_counts_real_rows_only_across_partial_and_empty_microbatches(tmp_path, quota, selected):
    a = stream(tmp_path, ["abc", "", "xyz"], pack_strategy="no_pack", **quota)
    # One row leaves a rank empty. Three rows span two accumulated microbatches.
    local = 2 if selected == 1 else 1
    report = preview_grain(lambda: plan([a], 3, 2 * selected), steps=8, dp=2, local_batch_size=local)
    assert report["steps"] == 1 and report["physical_slots"] == 4
    assert report["dummy_slots"] == 4 - selected
    assert report["rank_inputs"] == ([2, 0] if selected == 1 else [4, 2])
    assert report["data_epochs"] == {"a": selected / 2}
    item = report["streams"]["a"]
    assert item["source_records"] == 3 and item["admitted_records"] == 2
    assert item["selected_occurrences"] == item["rows"] == selected
    assert item["requested_share"] is None and item["exclusions"] == {"empty": 1}
    assert item["occurrences"]["trained"] == selected
    assert item["occurrences"]["pending"] == item["occurrences"]["dropped"] == 0


def test_quota_prefix_does_not_count_unseen_records_as_dropped(tmp_path):
    a = stream(tmp_path, ["abc", "def", "vwxyz"], pack_strategy="no_pack", choose=3)
    planner = plan([a], 4, 4)
    prefix = preview_grain(lambda: planner, steps=1, dp=2)
    counts = prefix["streams"]["a"]["occurrences"]
    assert counts["trained"] == 2 and counts["pending"] == 1 and counts["dropped"] == 0
    assert prefix["dummy_slots"] == 0
    full = preview_grain(lambda: planner, steps=2, dp=2)
    counts = full["streams"]["a"]["occurrences"]
    assert counts["trained"] == 3 and counts["pending"] == counts["dropped"] == 0
    assert full["dummy_slots"] == 1


@pytest.mark.parametrize(
    ("proportions", "requested", "effective"),
    [(True, None, "input_tokens"), (False, None, "row"), (True, "row", "row"), (True, "input_tokens", "input_tokens")],
)
def test_preview_reports_effective_unit(tmp_path, proportions, requested, effective):
    options = {"proportion": 0.5} if proportions else {}
    streams = [stream(tmp_path, ["abc"] * 8, sid, pack_strategy="no_pack", **options) for sid in ("a", "b")]
    request = {} if requested is None else {"mix_unit": requested}
    report = preview_grain(lambda: plan(streams, 2, 4, steps=2, **request), steps=2, dp=2)
    assert report["mix_unit"] == effective
    for item in report["streams"].values():
        actual = item["row_share"] if effective == "row" else item["input_share"]
        expected = (actual - 0.5) * 100 if proportions else None
        assert item["mix_deviation_pp"] == expected
    if effective != "row":
        assert report["streams"]["a"]["input_share"] == report["streams"]["b"]["input_share"] == 0.5


def test_reuse_counts_repeated_document_starts_across_accumulated_updates(tmp_path):
    a = stream(tmp_path, ["abc"], pack_strategy="no_pack")
    planner = plan([a], 4, 16, steps=2, mode="infinite", budget_policy="cumulative")
    prefix = preview_grain(lambda: planner, steps=1, dp=2)
    assert prefix["streams"]["a"]["reused_documents"] == 3
    result = preview_grain(lambda: planner, steps=3, dp=2)
    assert result["steps"] == 2 and result["rank_inputs"] == [8, 8]
    assert result["streams"]["a"]["files"] == 1
    assert result["streams"]["a"]["rows"] == 8
    assert result["streams"]["a"]["reused_documents"] == 7
    assert result["data_epochs"]["a"] == 8.0
    assert result["dummy_fraction"] == 0 and result["padding_tokens"] == 16


def test_masked_inputs_and_last_committed_epoch():
    window = StreamLossWindow(("a", "b"), device="cpu")
    owners = torch.tensor([0, 0, 0, 1, -1])
    labels = torch.tensor([-100, 1, 1, 1, -100])
    ce = torch.ones_like(labels, dtype=torch.float32)
    weights = torch.tensor([0.0, 0.0, 0.5, 1.0, 0.0])
    for epoch in (0.25, 0.75):
        window.observe(owners, ce, ce * weights, labels, weights)
        window.commit(2, data_epochs={"a": epoch})
    window.observe(owners * 0, ce, ce, labels)
    window.discard()
    result = window.flush()
    assert result["input_ratio_stream/a"] == 0.75 and result["ratio_stream/a"] == 0.5
    assert result["data_epoch_stream/a"] == 0.75 and "data_epoch_stream/b" not in result
    window.observe(owners, ce, ce, labels)
    window.commit(3)
    assert "data_epoch_stream/a" not in window.flush()


@pytest.mark.parametrize("steps", [True, 0, -1, 1.5])
def test_invalid_bound_rejected_before_opening_sources(steps):
    with pytest.raises(ValueError, match="steps"):
        preview_grain(lambda: pytest.fail("opened"), steps=steps, dp=1)


@pytest.mark.parametrize("policy", ["infinite", "strict", "drop_last"])
def test_required_passes_use_full_budget_while_exhaustion_limits_consumption(policy):
    rare = StreamExposure(
        sid="rare",
        unit="input_tokens",
        policy=policy,
        independent_epochs=policy == "infinite",
        share=0.05,
        capacity=100_000_000,
        planned=5_000_000_000,
        committed=0,
    )
    main = replace(rare, sid="main", share=0.95, capacity=120_000_000_000, planned=95_000_000_000)
    report = exposure_report([rare, main], steps=1000, completed_steps=0)
    row = report["streams"]["rare"]
    assert row["required_passes"] == 50
    assert row["first_exhaustion"] == 20 and row["first_exhaustion_estimated"]
    if policy == "infinite":
        assert row["achievable_passes"] == 50 and row["expected_reuse"] == 4_900_000_000
        assert "heavy reuse" in format_exposure_report(report)
    else:
        assert row["achievable_passes"] == 1 and row["expected_reuse"] == 0
        assert report["streams"]["main"]["expected_consumption"] == 99_900_000_000
        assert "insufficient capacity" in format_exposure_report(report)
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_historical_global_restart_forecast_waits_for_all_eligible_streams():
    a = StreamExposure(
        sid="a", policy="infinite", unit="input_tokens", share=0.5, planned=70, capacity=10, committed=10
    )
    b = replace(a, sid="b", capacity=90, committed=50)
    zero = replace(a, sid="zero", capacity=None, share=0, planned=0, committed=0)
    report = exposure_report([a, b, zero], steps=14, completed_steps=6)
    left, right = report["streams"]["a"], report["streams"]["b"]
    assert left["required_passes"] == 7 and left["achievable_passes"] == 2
    assert right["expected_consumption"] == 120
    assert right["first_exhaustion"] == 10
    assert left["remaining"] == 60 and left["committed_share"] == 1 / 6
    assert "exhaustion changes" in format_exposure_report(report)


def test_unknown_capacity_or_progress_is_never_inferred_from_filtered_source_passes():
    a = StreamExposure(
        sid="a",
        policy="strict",
        unit="row",
        planned=50,
        capacity=10,
        share=0.5,
        committed=None,
        source_passes=0.75,
        sample_size=5,
    )
    b = replace(a, sid="b", capacity=None, committed=2)
    report = exposure_report([a, b], steps=10, completed_steps=4)
    left, right = report["streams"].values()
    assert left["max_passes"] == 1 and left["achievable_passes"] is None
    assert left["committed_passes"] is left["remaining"] is right["committed_share"] is None
    assert right["first_exhaustion"] is right["required_passes"] is None
    assert "unknown" in format_exposure_report(report)
    assert left["sample_size"] == 5 and left["source_passes"] == 0.75


@pytest.mark.parametrize(
    ("quota", "target", "selected", "dropped"),
    [({"choose": 2}, 8, 2, 1), ({"repeat": 1.5}, 16, 5, 2)],
)
def test_quota_uses_admitted_records_before_repeat_and_excludes_incomplete_tail(
    tmp_path, quota, target, selected, dropped
):
    # Three usable documents of six tokens. Every full packed row consumes
    # five tokens, so the last committed row ends inside a document.
    source = stream(tmp_path, ["abcdef", "", "ghijkl", "mnopqr"], pack_strategy="hard_truncate", **quota)
    planner = plan([source], 4, target, mode="drop_last")
    assert planner.main_steps == 1
    initial = planner.snapshot()
    start = exposure_report(grain_exposure(planner), steps=1, completed_steps=0)["streams"]["a"]
    assert planner.snapshot() == initial
    assert start["capacity"] == 3 and start["planned"] == selected and start["dropped"] == dropped
    assert start["required_passes"] == selected / 3
    assert start["remaining"] == selected - dropped
    planner.ack(planner.advance())
    assert planner.occurrences["a"]["partial_tokens"] > 0
    row = exposure_report(grain_exposure(planner), steps=1, completed_steps=1)["streams"]["a"]
    assert row["achievable_passes"] == row["committed_passes"] == (selected - dropped) / 3
    assert row["remaining"] == 0 and row["coverage"] == (selected - dropped) / selected


def test_quota_exposure_survives_resume_without_changing_draws(tmp_path):
    a = stream(tmp_path, ["abc", "xyz"], repeat=2, pack_strategy="no_pack")

    def report(planner):
        return exposure_report(
            grain_exposure(planner), steps=planner.main_steps, completed_steps=planner.kernel.cursor.step
        )["streams"]["a"]

    live = plan([a], 4, 4)
    preview = preview_grain(lambda: live, steps=2, dp=1)
    assert report(live)["required_passes"] == 2
    live.ack(live.advance())
    saved = live.snapshot()
    resumed = plan([a], 4, 4, snapshot=saved)
    assert report(resumed)["remaining"] == 2
    assert resumed.snapshot() == saved
    with pytest.raises(ValueError, match="fresh planner"):
        preview_grain(lambda: resumed, steps=1, dp=1)
    step = live.advance()
    replay = resumed.advance()
    assert step == replay and live.refs == resumed.refs
    assert replay.digest == preview["step_digests"][1]
    live.ack(step)
    resumed.ack(replay)
    row = report(resumed)
    assert row == report(live) and resumed.snapshot() == live.snapshot()
    assert row["input_tokens"] == row["loss_tokens"] == 8
    assert row["input_share"] == row["loss_share"] == 1
    assert row["committed"] == 4 and row["remaining"] == 0 and row["committed_passes"] == 2
    assert row["first_exhaustion"] == 1 and not row["first_exhaustion_estimated"]


def test_exposure_keeps_observed_supervision_separate_from_input_mixing():
    a = StreamExposure(
        sid="a",
        unit="input_tokens",
        policy="strict",
        share=0.5,
        proportional=True,
        committed=30,
        input_tokens=30,
        loss_tokens=25,
    )
    b = replace(a, sid="b", committed=70, input_tokens=70, loss_tokens=15)
    report = exposure_report([a, b], steps=2, completed_steps=2)
    left, right = report["streams"].values()
    assert left["input_share"] == 0.3 and left["loss_share"] == 0.625
    assert left["mix_deviation_pp"] == -20 and right["mix_deviation_pp"] == pytest.approx(20)
    assert exposure_report([a], steps=2, completed_steps=2)["streams"]["a"]["mix_deviation_pp"] is None
    unknown = exposure_report([a, replace(b, loss_tokens=None)], steps=2, completed_steps=2)
    assert unknown["streams"]["a"]["loss_share"] is None
    assert unknown["streams"]["a"]["mix_deviation_pp"] == -20


def test_row_deviation_uses_rows_and_preserves_both_observed_token_shares():
    first = StreamExposure(
        sid="first",
        unit="row",
        policy="strict",
        share=0.5,
        proportional=True,
        committed=1,
        input_tokens=30,
        loss_tokens=10,
    )
    second = replace(first, sid="second", committed=3, input_tokens=10)
    result = exposure_report([first, second], steps=1, completed_steps=1)
    a, b = result["streams"].values()
    assert (a["mix_deviation_pp"], b["mix_deviation_pp"]) == (-25, 25)
    assert (a["input_share"], a["loss_share"]) == (0.75, 0.5)
    assert "mix delta (pp)" in format_exposure_report(result)
