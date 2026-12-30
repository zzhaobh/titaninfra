"""A change in available host RAM must not change the next Grain update."""

import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tests import test_grain_unified_mix_monitoring as monitoring
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.test_grain_unified_mix import IDS, _write, messages
from titaninfra.checkpointing import grain
from titaninfra.data import grain_workers


def _sources(root, mixed):
    # The actual Qwen3 fast tokenizer supervises thinking with weight .25
    # in z and masks it entirely in a. Give each z row a distinct prompt.
    cfg = messages(root, n=8 if mixed else 4)
    first, second = cfg.streams
    path = Path(first.local)
    rows = [json.loads(line) for line in path.read_text().splitlines()[:4]]
    for i, row in enumerate(rows):
        row["messages"][0]["content"] = " x" * (24 + 2 * i)
    _write(path, rows)

    if mixed:
        # z's projected share exceeds its capacity. The full a source is
        # larger than its projected share, so only z qualifies for preload.
        streams = [
            first.model_copy(update={"proportion": 0.75}),
            second.model_copy(update={"proportion": 0.25}),
        ]
    else:
        streams = [first.model_copy(update={"proportion": None, "pack_strategy": "no_pack"})]
    return replace(
        cfg, streams=streams, processors=cfg.processors[:len(streams)], asset_files=cfg.asset_files[:len(streams)],
        stream_loss_ids=IDS if mixed else (), num_workers=0, mode="infinite", steps=6, shuffle=False,
    )


def _cursor(loader):
    state = loader.state_dict()
    assert set(state) == {"data_plan"}
    raw = state["data_plan"]
    saved = json.loads(raw)
    # The pre-existing mode key records the end policy, independent of
    # materialization. A v3 cursor has no cache or prepared row payload.
    assert saved["version"] == 3 and saved["mode"] == "infinite"
    assert saved["planner"]["cursor"]["step"] == loader.index
    for name in ("materialization", "preload", "streaming", "cache", "prepared_rows", "prepared_bytes", "row_hits"):
        assert json.dumps(name).encode() not in raw
    return raw


def _prepared(loader):
    before = _cursor(loader)
    update = loader.prepare_step()
    refs = tuple(loader.planner.refs)
    assert update.step == loader.index and update.global_trajectories == len(refs)
    inputs = targets = 0
    rows = []
    for batch in loader.batches:
        kwargs = batch.as_input_dict()["loss_kwargs"]
        weights = kwargs["loss_weights"]
        assert torch.equal(weights.gt(0), batch.labels.ne(-100))
        assert not weights[batch.padding_mask].any()
        owners = kwargs.get("stream_ids")
        rows.append((
            batch.input.tolist(), batch.labels.tolist(), batch.positions.tolist(), batch.padding_mask.tolist(),
            weights.tolist(), owners.tolist() if owners is not None else None,
        ))
        inputs += int(batch.routing_token_counts.sum())
        targets += int(batch.loss_token_counts)
    assert inputs == update.global_input_tokens and targets == update.global_loss_tokens
    assert 0 < targets < inputs and before == _cursor(loader)
    return dict(update=update, refs=refs, rows=rows)


def _step(trainer):
    loader = trainer.dataloader
    prepared = _prepared(loader)
    lr = trainer.engine.optim.lr_schedulers.get_metrics()
    actual, gradient, parameters = monitoring._advance(trainer)
    assert actual == [(x, y, padding) for x, y, _, padding, _, _ in prepared["rows"]]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    return dict(
        prepared=prepared, lr=lr, gradient=gradient.tolist(), parameters=parameters.tolist(), cursor=_cursor(loader)
    )


def _check_delivery(loader, preload):
    cache = loader.worker_stats["cache"]
    assert set(cache) == {s.stream_id for s in loader.cfg.streams}
    for sid, row in cache.items():
        assert row["materialization_reason"]
        if preload and sid == IDS[0]:
            assert row["materialization"] == "preload"
            assert row["prepared_rows"] == 4 and row["prepared_bytes"] > 0 and row["row_hits"] > 0
        else:
            assert row["materialization"] == "streaming"
            assert row["prepared_rows"] == row["prepared_bytes"] == row["row_hits"] == 0


@pytest.mark.parametrize("mixed", [False, True], ids=["three-epochs-no-pack", "mixed-full-sample"])
def test_cold_resume_switches_materialization_without_moving_the_draw(tmp_path, monkeypatch, mtp_mesh, mixed):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    cfg = _sources(tmp_path, mixed)
    baseline, interrupted = tmp_path / "continuous", tmp_path / "interrupted"
    baseline.mkdir()
    interrupted.mkdir()
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 0)
    torch.manual_seed(73)
    with ExitStack() as stack:
        control = monitoring._start(stack, baseline, cfg, 1)
        trace = [_step(control) for _ in range(cfg.steps)]
        _check_delivery(control.dataloader, False)
    refs = [ref for step in trace for ref in step["prepared"]["refs"]]
    assert {r.row.stream_id for r in refs} == {s.stream_id for s in cfg.streams}
    assert len({r.row.input_tokens for r in refs}) > 1
    assert len({r.row.loss_tokens for r in refs}) > 1
    assert any(0.25 in weights for step in trace for *_, weights, _ in step["prepared"]["rows"])
    if not mixed:
        assert [(s.occurrence.epoch, s.occurrence.index) for r in refs for s in r.spans] == [
            (epoch, index) for epoch in range(3) for index in range(4)
        ]

    # Release every worker before a cold restore. The first transition
    # loses the entire pool and the second can prepare it again.
    torch.manual_seed(73)
    for attempt, available in enumerate((1 << 40, 0, 1 << 40), 1):
        monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda free=available: free)
        with ExitStack() as stack:
            trainer = monitoring._start(stack, interrupted, cfg, attempt)
            loader = trainer.dataloader
            first = (attempt - 1) * 2
            assert loader.index == first
            if first:
                assert _cursor(loader) == trace[first - 1]["cursor"]
                assert grain.peek(trainer) == grain.update_digest(trace[first]["prepared"]["update"])
            for index in range(first, first + 2):
                assert _step(trainer) == trace[index]
            _check_delivery(loader, bool(available))
            if loader.index == cfg.steps:
                assert loader.prepare_step() is None
                continue
            committed = _cursor(loader)
            assert trainer.transaction.save(loader.index)
            assert _prepared(loader) == trace[loader.index]["prepared"]
            # Simulate failure after delivery, before backward or commit.
            next(iter(loader))
            assert loader.drawn == 1 and _cursor(loader) == committed
