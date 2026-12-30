"""Offline DCP and journal replay at a media boundary inside one source record."""

from copy import deepcopy
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch.distributed.checkpoint as dcp

from tests.test_grain_interleaved_budget import _config, _open
from tests.test_grain_interleaved_chunks import _record, _source
from tests.test_grain_record_recovery import _commit
from tests.test_preflight_recovery import _seal
from titaninfra.checkpointing import grain as ck
from titaninfra.data.grain_loader import _batch_id
from titaninfra.data.grain_workers import streams


def _history(loader, lines):
    data = ck._plans(loader.state_dict())
    info = dict(
        run="records", step=loader.index, end=loader.main_steps, calibration=0, auto=False,
        dp=1, boundaries={}, ancestors=[], schedule={}, interleaved_sources=ck._interleaved_sources(loader),
    )
    assert info["interleaved_sources"] == {"vlm": 0}
    ck._history(data, info, lines, 0, False, 0)
    return data, info


def _next(loader, log):
    before = loader.state_dict()
    loader.prepare_step()
    refs = loader.planner.refs
    # Bind the actual collated inputs, including pixels, grids and shifted targets.
    batches = tuple(_batch_id(batch) for batch in loader.batches)
    assert loader.state_dict() == before
    plan, update = _commit(loader, log)
    assert len(batches) == update.gas
    return plan, update, refs, batches


@pytest.mark.parametrize("mixed", [False, True], ids=["pretrain", "cpt"])
def test_dcp_preserves_pending_interleaved_images_and_next_draw(tmp_path, mixed):
    cfg, tokenizer, _ = _source(tmp_path, [_record()], mixed=mixed)
    cfg = replace(cfg, global_batch_size=1)
    path = tmp_path / "step"
    journal = tmp_path / "steps.jsonl"
    with _open(cfg, tokenizer) as live, journal.open("w") as log:
        for _ in range(cfg.steps - 1):
            _commit(live, log)
            entry = ck._plans(live.state_dict())["occurrences"]["vlm"]
            if entry["partial_tokens"]:
                break
        assert (entry["partial_tokens"], entry["pending"], entry["trained"]) == (15, 1, 0)
        lines = journal.read_text().splitlines()
        data, info = _history(live, lines)
        assert data["continuous_interleaved"] == ["vlm"]
        assert data["planner"]["state"]["positions"]["vlm"] == [0, 15]
        saved = live.state_dict()
        dcp.save({"dataloader": live}, checkpoint_id=path, no_dist=True)
        expected = [_next(live, log) for _ in range(cfg.steps - live.index)]
        remaining = [ref for _, _, refs, _ in expected for ref in refs if ref.row.stream_id == "vlm"]
        assert [(r.spans[0].start, r.row.visual_patches) for r in remaining[:2]] == [(15, 8), (30, 8)]
        final = live.state_dict()
        _history(live, journal.read_text().splitlines())

    with _open(replace(cfg, window=1, lookahead=1), tokenizer) as restored, (tmp_path / "resume").open("w") as log:
        dcp.load({"dataloader": restored}, checkpoint_id=path, no_dist=True)
        assert restored.state_dict() == saved
        assert [_next(restored, log) for _ in expected] == expected
        assert restored.state_dict() == final

    # Keep the complete journal and reseal the altered plan. A whole-document
    # cursor cannot explain the partial record, even with a valid image index.
    for binding in (None, [], ["vlm", "vlm"], ["deepseek"]):
        bad = deepcopy(data)
        if binding is None:
            del bad["continuous_interleaved"]
        else:
            bad["continuous_interleaved"] = binding
        with pytest.raises(ValueError, match="inconsistent Grain FULL"):
            ck._history(_seal(bad), info, lines, 0, False, 0)


def test_pinned_whole_image_checkpoint_keeps_legacy_plan(tmp_path):
    cfg, tokenizer = _config(tmp_path, mixed=False)
    path = cfg.streams[0].local
    rows = pq.read_table(path).to_pylist()
    rows[0]["text_segments"][0] = "q " * 30
    pq.write_table(pa.Table.from_pylist(rows), path)
    original = streams(cfg.for_validation(1))["vlm"]
    current = streams(cfg)["vlm"]
    assert not original.continuous_interleaved and current.continuous_interleaved
    assert original.identity != current.identity
    old = replace(cfg, pinned=(original.identity,))
    journal = tmp_path / "legacy.jsonl"
    with _open(old, tokenizer) as live, journal.open("w") as log:
        assert not live.remote[0].continuous_interleaved
        _, _, refs, _ = _next(live, log)
        assert {span.occurrence.index for ref in refs for span in ref.spans} == {1, 2, 3}
        data, _ = _history(live, journal.read_text().splitlines())
        assert "continuous_interleaved" not in data
        assert data["occurrences"]["vlm"]["excluded"] >= 1
        assert data["occurrences"]["vlm"]["partial_tokens"] == 0
        saved = live.state_dict()
        expected = _next(live, log)
    with _open(replace(old, window=1), tokenizer) as restored, (tmp_path / "resume").open("w") as log:
        restored.load_state_dict(saved)
        assert _next(restored, log) == expected
    with _open(cfg, tokenizer) as fresh:
        with pytest.raises(ValueError, match="drift"):
            fresh.load_state_dict(saved)
