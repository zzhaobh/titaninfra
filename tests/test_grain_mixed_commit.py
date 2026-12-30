"""A finite mixed SFT update must survive a rejected stream ledger and a cold restart."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import replace

import pytest
import torch

from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.test_grain_materialization_replay import _sources
from tests.test_grain_prepared_delivery import _advance, _budget
from tests.test_grain_unified_mix import IDS
from tests.test_grain_unified_mix_monitoring import _start
from titaninfra.checkpointing import grain
from titaninfra.data.grain_exposure import grain_exposure


def _finite_mix(root):
    cfg = _sources(root, mixed=True)
    # Two passes over four rows qualify for preparation. Seven of eight
    # records in the other stream stay on the single-pass path.
    streams = [
        stream.model_copy(update={"proportion": None, "repeat": repeat})
        for stream, repeat in zip(cfg.streams, (2.0, 0.875), strict=True)
    ]
    return replace(cfg, streams=streams, steps=None, mode="strict")


def test_rejected_finite_mix_resumes_the_same_update_without_prepared_rows(tmp_path, monkeypatch, mtp_mesh):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cfg = _finite_mix(tmp_path)
    baseline, run = tmp_path / "baseline", tmp_path / "run"
    baseline.mkdir()
    run.mkdir()

    # Reuse the native update and independent stream CE checks. Locate a
    # joint update by its actual owners, independent of the packing order.
    _budget(monkeypatch, True)
    torch.manual_seed(73)
    with ExitStack() as stack:
        control = _start(stack, baseline, cfg, 1)
        reference = [_advance(control) for _ in range(control.dataloader.main_steps)]
        cache = control.dataloader.worker_stats["cache"]
        hot, cold = (cache[sid] for sid in IDS)
        assert hot["row_hits"] == hot["row_deliveries"] > 0
        assert cold["row_hits"] == 0 < cold["row_deliveries"]
    joint = [
        i for i, step in enumerate(reference)
        if i > 0
        and all(count.loss_tokens for count in step["update"].per_stream.values())
        and step["update"].per_stream[IDS[0]] != step["update"].per_stream[IDS[1]]
    ]
    assert joint, "expected a mixed update after the first checkpoint boundary"
    cut = joint[0]
    expected = reference[cut]
    draws = Counter(ref.row.stream_id for ref in expected["refs"])
    assert set(draws) == set(IDS)
    assert expected["parameters"] != reference[cut - 1]["parameters"]

    torch.manual_seed(73)
    with ExitStack() as stack:
        trainer = _start(stack, run, cfg, 1)
        loader = trainer.dataloader
        for step in reference[:cut]:
            assert _advance(trainer) == step
        committed = loader.state_dict()
        before = loader.worker_stats["cache"]
        assert trainer.transaction.save(cut)
        update = loader.prepare_step()
        assert update == expected["update"] and tuple(loader.planner.refs) == expected["refs"]
        after = loader.worker_stats["cache"]
        for sid, mode in zip(IDS, ("preload", "streaming"), strict=True):
            assert after[sid]["materialization"] == mode
            assert after[sid]["row_deliveries"] - before[sid]["row_deliveries"] == draws[sid]
            assert after[sid]["row_hits"] - before[sid]["row_hits"] == (draws[sid] if mode == "preload" else 0)

        batches = iter(loader)
        for _ in range(update.gas):
            next(batches)
        assert loader.matches_prepared_draw()
        # This preserves both global denominators, the ordered rows and
        # their tensor seals. Only the per-stream ownership has changed.
        ledger = update.per_stream
        first, second = IDS
        ledger[first], ledger[second] = ledger[second], ledger[first]
        assert not loader.matches_prepared_draw()
        with pytest.raises(ValueError, match="invalid commit"):
            loader.commit(cut)
        assert loader.state_dict() == committed
        assert loader.index == trainer.engine.num_completed_steps == cut

    # Discard both readers and the optional cache. The checkpoint must
    # restore the rejected update, including optimizer state and supervision.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cold"))
    _budget(monkeypatch, False)
    with ExitStack() as stack:
        resumed = _start(stack, run, cfg, 2)
        loader = resumed.dataloader
        assert loader.state_dict() == committed
        assert grain.peek(resumed) == grain.update_digest(expected["update"])
        assert _advance(resumed) == expected
        cache = loader.worker_stats["cache"]
        assert set(cache) == set(IDS)
        for sid, stats in cache.items():
            assert stats["materialization"] == "streaming" and stats["row_hits"] == 0
            assert stats["row_deliveries"] == draws[sid]
        for step in reference[cut + 1:]:
            assert _advance(resumed) == step
        assert loader.prepare_step() is None
        exposure = {item.sid: item for item in grain_exposure(loader.planner)}
        for sid, total in zip(IDS, (8, 7), strict=True):
            assert exposure[sid].committed == exposure[sid].planned == total
            assert exposure[sid].dropped == 0
