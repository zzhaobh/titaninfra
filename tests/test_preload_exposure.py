"""Use real packed rows to reconcile a preload report with committed draws and DCP."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests.test_preload_mix import _legacy_loss_state, _sparse_labels
from tests.test_stream_loss_data import _IDS, _build, _streams
from titaninfra.data.token_dataloader import TokenTextDataLoader


def test_report_requires_no_metrics_or_pool_read_and_omits_uncommitted_steps(tmp_path, monkeypatch):
    cfg = TokenTextDataLoader.Config(streams=_streams(tmp_path, short=True), gas=2)
    with _build(cfg, rows=1, dp=2) as plain, _build(replace(cfg, stream_loss_ids=_IDS), rows=1, dp=2) as logged:
        state = plain.state_dict()
        with monkeypatch.context() as patch:
            patch.setattr(plain, "_pool", lambda *args: pytest.fail("extra pool access"))
            start = plain.stream_exposure(completed_steps=0, steps=3)
        assert [s.sid for s in start] == list(_IDS)
        assert [s.capacity for s in start] == [2, 4]
        # 12 global slots / (0.5/2 + 0.5/4) = 32 projected inputs.
        assert all(s.planned == 16 and s.sample_size == 2 and s.committed == 0 for s in start)
        assert plain.state_dict() == state and plain.last_draw == () and plain.data_epochs is None

        for micro in range(1, 5):
            assert torch.equal(next(plain).labels, next(logged).labels)
            assert plain.state_dict() == logged.state_dict()
            assert plain.stream_exposure(completed_steps=0, steps=3) == start
            if micro >= 2:
                # A fourth microbatch can be fetched before the second optimizer update fails.
                first = plain.stream_exposure(completed_steps=1, steps=3)
                tracked = logged.stream_exposure(completed_steps=1, steps=3)
                assert first == [replace(s, loss_tokens=None) for s in tracked]
                assert [s.committed for s in first] == [6, 4]
                assert [s.input_tokens for s in first] == [6, 4]
                assert [s.loss_tokens for s in tracked] == [6, 4]
                assert all(s.proportional for s in first)
                assert [s.first_exhaustion for s in first] == [1, 1]
        second = plain.stream_exposure(completed_steps=2, steps=None)
        assert [s.committed for s in second] == [10, 12]
        assert all(s.planned is None for s in second)


def test_unmonitored_input_mix_never_recounts_labels_for_sampling_or_reporting(tmp_path, monkeypatch):
    cfg = TokenTextDataLoader.Config(streams=_streams(tmp_path, short=True))
    monkeypatch.setattr("titaninfra.data.token_dataloader._loss_tokens", lambda item: pytest.fail("label rescan"))
    with _build(cfg) as loader:
        next(loader)
        saved = loader.state_dict()
        loader.load_state_dict(saved)
        rows = loader.stream_exposure(completed_steps=1, steps=2)
        assert [row.input_tokens for row in rows] == [2, 4]
        assert all(row.loss_tokens is None for row in rows)


def test_saved_loss_unit_reprices_capacity_and_replays_commits_after_resize(tmp_path, monkeypatch):
    cfg = TokenTextDataLoader.Config(streams=_streams(tmp_path, short=True), gas=2)
    _sparse_labels(monkeypatch)
    with _build(cfg) as saved, _build(replace(cfg, gas=1), rows=2, dp=2) as restored:
        saved.load_state_dict(_legacy_loss_state(saved))
        next(saved)
        next(saved)
        checkpoint = tmp_path / "step-1"
        dcp.save({"dataloader": saved.state_dict()}, checkpoint_id=checkpoint, no_dist=True)
        assert [s.capacity for s in restored.stream_exposure(completed_steps=0, steps=3)] == [2, 4]
        dcp.load({"dataloader": restored}, checkpoint_id=checkpoint, no_dist=True)
        records = restored.stream_exposure(completed_steps=1, steps=3)
        assert records == saved.stream_exposure(completed_steps=1, steps=3)
        assert [s.capacity for s in records] == [2, 1]
        assert [s.committed for s in records] == [4, 2]
        assert [s.loss_tokens for s in records] == [4, 2]
        assert all(s.input_tokens is None for s in records)
        assert all(s.unit == "loss_tokens" and s.planned == 8 for s in records)


def test_row_exposure_counts_observed_inputs_and_supervision_only_when_monitored(tmp_path, monkeypatch):
    cfg = TokenTextDataLoader.Config(streams=_streams(tmp_path, short=True), mix_unit="row", gas=2)
    _sparse_labels(monkeypatch)
    with _build(cfg) as plain, _build(replace(cfg, stream_loss_ids=_IDS)) as logged:
        for _ in range(2):
            assert torch.equal(next(plain).labels, next(logged).labels)
        untracked = plain.stream_exposure(completed_steps=1, steps=2)
        assert all(s.input_tokens is None and s.loss_tokens is None for s in untracked)
        for _ in range(2):
            next(logged)
        observed = logged.stream_exposure(completed_steps=1, steps=2)
        for i, (raw, tracked) in enumerate(zip(untracked, observed, strict=True)):
            assert raw == replace(tracked, input_tokens=None, loss_tokens=None)
            assert tracked.unit == "row" and tracked.proportional
            assert tracked.input_tokens == tracked.committed * (2, 4)[i]
            assert tracked.loss_tokens == tracked.committed * (2, 1)[i]


def test_first_pool_totals_survive_eviction(tmp_path, monkeypatch):
    stream, _ = _streams(tmp_path, short=True)
    streams = [stream.model_copy(update={"stream_id": f"part{i}"}) for i in range(8)]
    with _build(TokenTextDataLoader.Config(streams=streams)) as loader:
        assert len(loader._pools) < len(streams)
        monkeypatch.setattr(loader, "_pool", lambda *args: pytest.fail("pool cache miss"))
        rows = loader.stream_exposure(completed_steps=0, steps=4)
        assert len(rows) == 8
        assert all(s.capacity == 2 and s.planned == 2 for s in rows)


@pytest.mark.parametrize("version", [2, 3])
def test_same_basename_unset_ids_work_for_new_runs_and_legacy_dcp(tmp_path, monkeypatch, version):
    streams = []
    for stream in _streams(tmp_path, short=True):
        target = tmp_path / stream.stream_id / "train.parquet"
        target.parent.mkdir()
        Path(stream.local).rename(target)
        streams.append(stream.model_copy(update={"local": str(target), "stream_id": None}))
    cfg = TokenTextDataLoader.Config(streams=streams)
    if version == 3:
        monkeypatch.setattr(TokenTextDataLoader, "_image_recipes", lambda self: ((0, "pinned"),))
    with _build(cfg) as auto, _build(replace(cfg, mix_unit="input_tokens")) as explicit:
        for _ in range(3):
            assert torch.equal(next(auto).labels, next(explicit).labels)
            assert auto.state_dict() == explicit.state_dict()
    with _build(replace(cfg, mix_unit="row")) as old, _build(cfg) as restored:
        next(old)
        assert old.state_dict()["token_loader_version"] == version
        checkpoint = tmp_path / "v-old"
        dcp.save({"dataloader": old.state_dict()}, checkpoint_id=checkpoint, no_dist=True)
        dcp.load({"dataloader": restored}, checkpoint_id=checkpoint, no_dist=True)
        rows = restored.stream_exposure(completed_steps=1, steps=4)
        assert rows == old.stream_exposure(completed_steps=1, steps=4)
        assert [s.sid for s in rows] == ["stream_0_train.parquet", "stream_1_train.parquet"]
        assert sum(s.committed for s in rows) == 2 and all(s.unit == "row" for s in rows)
        assert torch.equal(next(restored).labels, next(old).labels)


@pytest.mark.parametrize("unit", [None, "input_tokens"])
def test_duplicate_explicit_ids_remain_invalid(tmp_path, unit):
    streams = [s.model_copy(update={"stream_id": "same"}) for s in _streams(tmp_path, short=True)]
    with pytest.raises(ValueError, match="distinct|duplicate"):
        _build(TokenTextDataLoader.Config(streams=streams, mix_unit=unit))


@pytest.mark.parametrize("key,amounts", [("choose", (1, 3)), ("repeat", (0.5, 1.5))])
def test_legacy_quota_reports_packed_weights_instead_of_record_coverage(tmp_path, key, amounts):
    streams = [
        s.model_copy(update={"proportion": None, key: amount})
        for s, amount in zip(_streams(tmp_path, short=True), amounts, strict=True)
    ]
    cfg = TokenTextDataLoader.Config(streams=streams, gas=2, training_steps=1, legacy_quotas=True)
    with _build(cfg) as loader:
        rows = loader.stream_exposure(completed_steps=0, steps=None)
        assert [s.planned for s in rows] == [1, 3]
        assert all(s.policy == "preload" and s.capacity == 1 and s.unit == "row" for s in rows)
        assert all(s.quota is None and "legacy packed pool" in s.notes for s in rows)
        next(loader)
        next(loader)
        final = loader.stream_exposure(completed_steps=1, steps=1)
        assert sum(s.committed for s in final) == 4


def test_incomplete_document_does_not_advance_an_occurrence(tmp_path):
    from tests.test_grain_plan import stream

    # Split two complete six-token rows across three documents. The first
    # row only contains a prefix of the first record.
    source = stream(tmp_path, ["ABCDEFGH", "ij", "kl"], choose=3, pack_strategy="hard_truncate")
    cfg = TokenTextDataLoader.Config(streams=[source.config], shuffle=False, stream_loss_ids=("a",))
    with _build(cfg, rows=1) as loader:
        assert loader.quota_plan.steps == 2
        next(loader)
        first, = loader.stream_exposure(completed_steps=1, steps=2)
        assert first.capacity == first.planned == 3 and first.committed == 0
        assert first.first_exhaustion == 2
        assert loader.data_epochs == {"a": 0}
        saved = loader.state_dict()
        assert saved["token_loader_version"] == 5
        next(loader)
        assert loader.stream_exposure(completed_steps=1, steps=2) == [first]
        final, = loader.stream_exposure(completed_steps=2, steps=2)
        assert final.committed == 3 and final.dropped == 0 and loader.data_epochs == {"a": 1}
        loader.load_state_dict(saved)
        assert loader.data_epochs == {"a": 0}
        assert loader.stream_exposure(completed_steps=1, steps=2) == [first]
        next(loader)
        assert loader.stream_exposure(completed_steps=2, steps=2) == [final]


def test_repeat_tail_accounted_once_with_and_without_metrics_after_restore(tmp_path):
    from tests.test_grain_plan import stream

    source = stream(tmp_path, ["ABC", "", "abc", "xyz"], repeat=1.5, pack_strategy="no_pack")
    cfg = TokenTextDataLoader.Config(streams=[source.config], shuffle=False, gas=2, num_mtp_layers=1)
    with _build(cfg, dp=2, rows=1, rank=1) as plain:
        plan = plain.quota_plan
        assert plan.steps == 2 and plan.padding_rows == 3
        next(plain)
        next(plain)
        before = plain.stream_exposure(completed_steps=1, steps=2)
        assert before[0].capacity == 3 and before[0].committed == 4 and before[0].planned == 5
        assert before[0].quota == 1.5 and before[0].first_exhaustion == 1
        saved = plain.state_dict()
        tracked = replace(cfg, stream_loss_ids=("a",), quota_plan=plan)
        with _build(tracked, dp=2, rows=1, rank=1) as resumed:
            resumed.load_state_dict(saved)
            assert resumed.stream_exposure(completed_steps=1, steps=2) == before
            assert resumed.data_epochs == {"a": 4 / 3}
            for _ in range(2):
                batch = next(resumed)
                assert torch.equal(batch.input, next(plain).input)
                assert batch.padding_mask.all() and batch.labels.eq(-100).all()
                assert batch.loss_token_counts.item() == batch.routing_token_counts.item() == 0
                kwargs = batch.model_kwargs["loss_kwargs"]
                assert kwargs["stream_ids"].eq(-1).all() and not kwargs["mtp_target_mask"].any()
                assert resumed.state_dict() == plain.state_dict()
            assert resumed.stream_exposure(completed_steps=1, steps=2) == before
            final = resumed.stream_exposure(completed_steps=2, steps=2)
            assert plain.stream_exposure(completed_steps=2, steps=2) == final
            assert final[0].committed == 5 and final[0].dropped == 0
            assert resumed.data_epochs == {"a": 5 / 3}


@pytest.mark.parametrize("index,value", [(4, ((0, "other"),)), (5, "stale-plan"), (6, True), (6, 7)])
def test_quota_mismatch_fails_before_replay(tmp_path, monkeypatch, index, value):
    from tests.test_grain_plan import stream

    source = stream(tmp_path, ["AB", "CD"], choose=2, pack_strategy="no_pack")
    with _build(TokenTextDataLoader.Config(streams=[source.config])) as loader:
        next(loader)
        saved = loader.state_dict()
        cursor = list(saved["yielded"])
        cursor[index] = value
        monkeypatch.setattr(loader, "_draw_rows", lambda: pytest.fail("unexpected draw"))
        with pytest.raises(ValueError, match="quota"):
            loader.load_state_dict(saved | {"yielded": tuple(cursor)})
        assert loader.state_dict() == saved
