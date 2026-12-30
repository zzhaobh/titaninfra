"""Offline Grain artifacts must preserve the live SFT sampler, updates and restart."""

import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tests import test_grain_unified_mix_monitoring as training
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.test_grain_materialization_integrity import _count_builds, _payload, _step
from tests.test_grain_unified_mix import IDS, _write, build, messages
from titaninfra.config import MessageMaskConfig
from titaninfra.data import grain_documents, grain_prepare, grain_workers
from titaninfra.data.grain_records import convert

_SID = IDS[0]
_WIDTH = 64
_COUNT = 6


@pytest.fixture
def sft(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    source = tmp_path / "source"
    source.mkdir()
    cfg = messages(source, n=_COUNT)
    first = cfg.streams[0]
    path = Path(first.local)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    # Keep the long bookends. Short, individually identifiable conversations
    # in between must share rows, and thinking has a fractional loss weight.
    for i, row in enumerate(rows[1:-1], 1):
        row["messages"][0]["content"] = str(i)
        row["messages"][1]["blocks"][-1]["text"] = " yes"
    _write(path, rows)
    return replace(
        cfg, streams=[first.model_copy(update={"proportion": None})], processors=cfg.processors[:1],
        asset_files=cfg.asset_files[:1], stream_loss_ids=(), mode="infinite", steps=4, num_workers=0,
    )


def _publish(cfg, *, prepack):
    stream = grain_workers.streams(cfg)[_SID]
    result = grain_prepare.prepare(stream, _WIDTH, cfg.pad_id, prepack=prepack)
    assert result["count"] == _COUNT and result["bytes"] > 0
    return Path(result["manifest"])


def _bundle(cfg, root):
    path = root / "source" / "chat.parquet"
    convert(cfg.streams[0].local, path, stream_id=_SID)
    return replace(cfg, streams=[cfg.streams[0].model_copy(update={"local": str(path)})])


def _advance(trainer):
    loader = trainer.dataloader
    update = loader.prepare_step()
    refs = tuple(loader.planner.refs)
    assert update.global_trajectories == sum(len(ref.spans) for ref in refs)
    rows = [_payload(batch) for batch in loader.batches]
    losses = []
    criterion = trainer.loss

    def observe(*args, **kwargs):
        result = criterion(*args, **kwargs)
        losses.append(float(result[0].detach()))
        return result

    with patch.object(trainer, "loss", observe):
        actual, gradient, parameters = training._advance(trainer)
    assert actual == [(x, y, mask) for x, y, _, mask, _ in rows]
    assert len(losses) == update.gas and sum(losses) > 0
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    return dict(
        update=update, refs=refs, rows=rows, losses=losses, gradient=gradient.tolist(),
        parameters=parameters.tolist(), cursor=loader.state_dict(),
    )


def _budget(monkeypatch, preload):
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: (1 << 40) if preload else 0)


@pytest.mark.parametrize("preload", [False, True], ids=["streaming", "preload"])
def test_close_preserves_delivery_stats_and_releases_rows(sft, monkeypatch, preload):
    _budget(monkeypatch, preload)
    _publish(sft, prepack=True)
    with build(sft, width=_WIDTH) as loader:
        for _ in range(sft.steps):
            _step(loader)
        live = loader.worker_stats
        row = live["cache"][_SID]
        assert row["row_deliveries"] > 0 and row["offline_rows"] > 0
        assert row["row_hits"] == (row["row_deliveries"] if preload else 0)
        assert row["materialization"] == ("preload" if preload else "streaming")

    assert not loader.workers._inline_records
    final = loader.worker_stats
    assert final["cache"][_SID] == {**row, "capacity_bytes": 0}
    assert final["budget"]["cache_resident_bytes"] == final["budget"]["cache_capacity_bytes"] == 0
    assert final["budget"]["cache_row_hits"] == row["row_hits"]
    assert final["budget"]["cache_offline_rows"] == row["offline_rows"]
    # Each consumer gets its own snapshot, even after a repeated shutdown.
    final["cache"][_SID]["row_hits"] = -1
    loader.workers.close()
    assert loader.worker_stats["cache"][_SID] == {**row, "capacity_bytes": 0}


@pytest.mark.parametrize("bundle", [False, True], ids=["jsonl", "record-v1"])
def test_offline_and_live_sft_match_through_native_updates(tmp_path, monkeypatch, mtp_mesh, sft, bundle):
    cfg = _bundle(sft, tmp_path) if bundle else sft

    def inventory():
        return {p: p.read_bytes() for p in (tmp_path / "source").rglob("*") if p.is_file()}

    original = inventory()
    reference = None
    for kind in ("raw", "tokens", "packed"):
        # Keep the publications independent so a prepacked hit cannot
        # accidentally hide a broken token-only reader.
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / f"cache-{kind}"))
        if kind != "raw":
            _publish(cfg, prepack=kind == "packed")
        for preload in (False, True):
            root = tmp_path / f"{kind}-{preload}"
            root.mkdir()
            with monkeypatch.context() as probe, ExitStack() as stack:
                _budget(probe, preload)
                builds = _count_builds(probe)
                if kind != "raw":
                    probe.setattr(grain_documents, "_document", lambda *a, **k: pytest.fail("re-encoded offline SFT"))
                torch.manual_seed(73)
                trainer = training._start(stack, root, cfg, 1)
                trace = [_advance(trainer) for _ in range(cfg.steps)]
                cache = trainer.dataloader.worker_stats["cache"][_SID]
            if reference is None:
                reference = trace
                assert any(len(ref.spans) > 1 for step in trace for ref in step["refs"])
                assert any(0.25 in row[-1] for step in trace for row in step["rows"])
            assert trace == reference
            delivered = sum(len(step["refs"]) for step in trace)
            assert cache["materialization"] == ("preload" if preload else "streaming")
            assert cache["row_deliveries"] == delivered
            assert cache["row_hits"] == (delivered if preload else 0)
            rows = cache["prepared_rows"] if preload else delivered
            assert rows > 0
            assert len(builds) == (0 if kind == "packed" else rows)
            assert cache["offline_rows"] == (rows if kind == "packed" else 0)
            if kind == "raw":
                assert cache["offline_records"] == 0
            else:
                assert cache["offline_records"] >= _COUNT
    assert inventory() == original


def test_committed_raw_update_resumes_from_cold_packed_stream(tmp_path, monkeypatch, mtp_mesh, sft):
    _budget(monkeypatch, True)
    with ExitStack() as stack:
        trainer = training._start(stack, tmp_path, sft, 1)
        committed = _advance(trainer)["cursor"]
        assert trainer.dataloader.worker_stats["cache"][_SID]["row_hits"] > 0
        assert trainer.transaction.save(1)
        expected = _advance(trainer)
    # Move from JSONL to its verified RecordV1 copy without warmed readers or metadata.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "new-cache"))
    converted = _bundle(sft, tmp_path)
    _publish(converted, prepack=True)
    _budget(monkeypatch, False)
    with ExitStack() as stack:
        resumed = training._start(stack, tmp_path, converted, 2)
        assert resumed.dataloader.state_dict() == committed
        assert _advance(resumed) == expected
        cache = resumed.dataloader.worker_stats["cache"][_SID]
        assert cache["materialization"] == "streaming" and cache["row_hits"] == 0
        assert cache["offline_records"] and cache["offline_rows"]


def _delivery(cfg):
    with build(cfg, width=_WIDTH) as loader:
        trace = []
        layouts = []
        for _ in range(cfg.steps):
            loader.prepare_step()
            for ref in loader.planner.refs:
                layouts.append(tuple((s.occurrence.index, s.start, s.stop) for s in ref.spans))
            trace.append(_step(loader)[0])
        return trace, layouts, loader.worker_stats["cache"][_SID]


def test_shuffle_reuses_tokens_but_rebuilds_changed_spans(sft, monkeypatch):
    _budget(monkeypatch, False)
    shuffled = replace(sft, shuffle=True)
    _, natural, _ = _delivery(sft)
    expected, layouts, _ = _delivery(shuffled)
    changed = set(layouts) - set(natural)
    assert changed
    _publish(sft, prepack=True)
    monkeypatch.setattr(grain_documents, "_document", lambda *a, **k: pytest.fail("shuffle re-encoded SFT"))
    builds = _count_builds(monkeypatch)
    actual, spans, cache = _delivery(shuffled)
    assert actual == expected and spans == layouts
    assert cache["offline_records"] and changed <= set(builds)
    assert len(builds) + cache["offline_rows"] == len(layouts)


def test_changed_padding_reuses_only_tokens(sft, monkeypatch):
    _budget(monkeypatch, False)
    changed = replace(sft, pad_id=151643)
    # The placement pass sorts by attention cost within a draw. Compare
    # builder calls in delivery order, and planner spans in sampler order.
    with monkeypatch.context() as control:
        expected_builds = _count_builds(control)
        expected, layouts, _ = _delivery(changed)
    assert len(expected_builds) == len(layouts)
    _publish(sft, prepack=True)
    monkeypatch.setattr(grain_documents, "_document", lambda *a, **k: pytest.fail("pad change re-encoded SFT"))
    builds = _count_builds(monkeypatch)
    actual, spans, cache = _delivery(changed)
    assert actual == expected and spans == layouts
    assert cache["offline_records"] > 0 and cache["offline_rows"] == 0
    assert builds == expected_builds


def test_changed_supervision_reads_source_and_rejects_old_cursor(sft, monkeypatch):
    _budget(monkeypatch, False)
    masked = sft.streams[0].model_copy(update={"message_mask": MessageMaskConfig(type_overrides={"thinking": 0.0})})
    changed = replace(sft, streams=[masked])
    expected, _, _ = _delivery(changed)
    _publish(sft, prepack=True)
    old, _, hits = _delivery(sft)
    assert hits["offline_rows"] > 0
    actual, _, cache = _delivery(changed)
    assert actual == expected and cache["offline_records"] == cache["offline_rows"] == 0
    assert actual[0][0].global_input_tokens == old[0][0].global_input_tokens
    assert actual[0][0].global_loss_tokens < old[0][0].global_loss_tokens
    with build(changed, width=_WIDTH) as loader, pytest.raises(ValueError, match="drift|mismatch|conflict"):
        loader.load_state_dict(old[0][2])


@pytest.mark.parametrize("preload", [False, True], ids=["streaming", "preload"])
def test_corrupt_prepared_shard_is_fatal_before_delivery(sft, monkeypatch, preload):
    manifest = _publish(sft, prepack=True)
    shard = manifest.parent / "part-00000000.msgpack"
    damaged = bytearray(shard.read_bytes())
    damaged[-1] ^= 1
    shard.write_bytes(damaged)
    _budget(monkeypatch, preload)
    with pytest.raises(ValueError, match="prepared.*shard|shard.*prepared"), build(sft, width=_WIDTH) as loader:
        loader.prepare_step()
