"""Ordinary Grain selection on physical source records, packed labels and committed cursors."""

import json
from collections import Counter
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch.distributed.checkpoint as dcp

from tests.test_grain_plan import Text
from titaninfra.config import MessageMaskConfig, StreamConfig
from titaninfra.data.elastic_plan import FiniteTail
from titaninfra.data.grain_exposure import grain_exposure
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.engine.grain import Processor

ASSETS = Path(__file__).parent / "fixtures/tokenizers/qwen3"
IDS = ("z", "a")
_ADMITTED = ((0, 2, 3, 4, 6, 7, 8, 9, 10, 11), (1, 2, 3, 5, 6))


def build(cfg, width=64, rows=1):
    return closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=width,
            num_tokens_per_microbatch=width * rows,
        )
    )


def _write(path, rows):
    if path.suffix == ".parquet":
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
    else:
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _finite_text(root, kind):
    streams = []
    request = (7, 3) if kind == "choose" else (1.5, 0.5)
    for i, name in enumerate(IDS):
        path = root / ("upper.jsonl" if i == 0 else "lower.parquet")
        start = ord("Aa"[i])
        _write(
            path,
            [{"id": f"{name}{j}", "text": chr(start + j) * 5 if j in _ADMITTED[i] else ""} for j in range((12, 7)[i])],
        )
        streams.append(
            StreamConfig(
                local=str(path),
                stream_id=name,
                tokenizer_name="test",
                add_bos_eos=False,
                pack_strategy="no_pack",
                **{kind: request[i]},
            )
        )
    return GrainLoader.Config(
        streams=streams,
        processors=[Text, Text],
        asset_files=[(__file__,)] * 2,
        label_vocab_size=256,
        stream_loss_ids=IDS,
        seed=17,
        shuffle=False,
        mode="drop_last",
        global_batch_size=4,
    )


def _text_update(loader):
    before = loader.state_dict()
    info = loader.prepare_step()
    assert loader.state_dict() == before
    ids = []
    iterator = iter(loader)
    for _ in range(info.gas):
        batch = next(iterator)
        owners = batch.as_input_dict()["loss_kwargs"]["stream_ids"]
        for x, y, mask, stream in zip(
            batch.input.view(-1, 4),
            batch.labels.view(-1, 4),
            batch.padding_mask.view(-1, 4),
            owners.view(-1, 4),
            strict=True,
        ):
            if mask.all():
                assert y.eq(-100).all() and stream.eq(-1).all()
                continue
            assert not mask.any() and x.eq(x[0]).all() and y.eq(x).all()
            index = int(x[0] >= ord("a"))
            assert stream.eq(index).all()
            ids.append((IDS[index], int(x[0]) - ord("Aa"[index])))
    assert len(ids) == 4 and info.global_input_tokens == info.global_loss_tokens == 16
    assert loader.state_dict() == before
    loader.commit(info.step)
    return info, Counter(ids)


@pytest.mark.parametrize("kind", ["choose", "repeat"])
def test_filtered_global_quotas_tail_and_real_dcp_replay(tmp_path, kind):
    cfg = _finite_text(tmp_path, kind)
    counts = (7, 3) if kind == "choose" else (15, 3)
    with pytest.raises(FiniteTail), build(replace(cfg, mode="strict"), 4):
        pytest.fail("strict quotas must reject the untrainable remainder")
    with build(cfg, 4, 3) as loader:
        assert loader.auto and loader.main_steps == sum(counts) // 4
        expected = Counter()
        for i, sid in enumerate(IDS):
            selected = loader.planner.selection[sid]
            assert [doc.occurrence.index for doc in selected] == list((_ADMITTED[i] * 2)[: counts[i]])
            assert [doc.occurrence.epoch for doc in selected] == [j // len(_ADMITTED[i]) for j in range(counts[i])]
            expected.update((sid, doc.occurrence.index) for doc in selected)
        first, trained = _text_update(loader)
        assert first.gas == 2 and first.dummy_slots == 8
        saved = loader.state_dict()
        # A prepared but uncommitted update is not part of the checkpoint.
        next_update = loader.prepare_step()
        dcp.save({"dataloader": loader}, checkpoint_id=tmp_path / "cursor", no_dist=True)
        with build(cfg, 4, 1) as resumed:
            dcp.load({"dataloader": resumed}, checkpoint_id=tmp_path / "cursor", no_dist=True)
            assert resumed.state_dict() == saved
            for step in range(1, loader.main_steps):
                left, ids = _text_update(loader)
                right, replayed = _text_update(resumed)
                if step == 1:
                    assert left == next_update
                assert left.row_hashes == right.row_hashes and left.plan_digest == right.plan_digest
                assert ids == replayed and resumed.state_dict() == loader.state_dict()
                trained.update(ids)
        assert trained <= expected and (expected - trained).total() == 2
        assert loader.terminal_audit["totals"]["dropped"][0] == 8
        report = {r.sid: r for r in grain_exposure(loader.planner)}
        for i, sid in enumerate(IDS):
            row = report[sid]
            actual = sum(n for (owner, _), n in trained.items() if owner == sid)
            assert (row.capacity, row.planned, row.committed, row.dropped) == (
                len(_ADMITTED[i]),
                counts[i],
                actual,
                counts[i] - actual,
            )
            assert row.input_tokens == row.loss_tokens == 4 * actual
        assert (report["z"].first_exhaustion is not None) == (kind == "repeat")


def test_oversubscribed_choose_fails_before_first_draw(tmp_path):
    cfg = _finite_text(tmp_path, "choose")
    cfg.streams[1] = cfg.streams[1].model_copy(update={"choose": 6})
    with pytest.raises(ValueError, match="selection shortfall.*admitted=5"), build(cfg, 4):
        pytest.fail("quota admission should have failed")


def messages(root, *, quota=False, n=18):
    """Each physical message takes more than half a row, with different prompt costs."""
    streams = []
    for i, sid in enumerate(IDS):
        source = root / f"{sid}.jsonl"
        rows = [
            {
                "id": f"{sid}-{j}",
                "messages": [
                    {"role": "user", "content": " x" * (32, 17)[i]},
                    {
                        "role": "assistant",
                        "blocks": [
                            {"type": "thinking", "text": "why why"},
                            {"type": "text", "text": " yes" * (3 + j % 2)},
                        ],
                    },
                ],
            }
            for j in range(n)
        ]
        _write(source, rows)
        selection = {"choose": (7, 3)[i]} if quota else {"proportion": 0.5}
        streams.append(
            StreamConfig(
                local=str(source),
                stream_id=sid,
                family="qwen3",
                tokenizer_name="qwen3",
                data_type="messages",
                pack_strategy="full_sample",
                message_mask=MessageMaskConfig(type_overrides={"thinking": (0.25, 0.0)[i]}),
                **selection,
            )
        )
    return GrainLoader.Config(
        streams=streams,
        processors=[Processor(str(ASSETS), True)] * 2,
        asset_files=[(str(ASSETS / "tokenizer.json"),)] * 2,
        label_vocab_size=152064,
        stream_loss_ids=IDS,
        global_batch_size=2,
        seed=17,
        shuffle=False,
        steps=None if quota else 5,
        budget_policy="cumulative",
    )


def _trace(cfg):
    trace = []
    with build(cfg) as loader:
        assert loader.mix_unit == (cfg.mix_unit or "input_tokens")
        for _ in range(loader.main_steps):
            u = loader.prepare_step()
            before = loader.state_dict()
            physical = []
            labels = []
            it = iter(loader)
            for _ in range(u.gas):
                batch = next(it)
                owners = batch.as_input_dict()["loss_kwargs"]["stream_ids"]
                real = ~batch.padding_mask
                if real.any():
                    (owner,) = owners[real].unique().tolist()
                    assert 32 < int(real.sum()) <= 64
                    physical.append((IDS[owner], tuple(batch.input[real].tolist())))
                    labels.append(int(batch.labels.ne(-100).sum()))
            assert loader.state_dict() == before
            assert sum(labels) == u.global_loss_tokens
            trace.append((physical, labels))
            loader.commit(u.step)
    return trace


def test_input_tokens_row_and_mask_only_changes(tmp_path):
    cfg = messages(tmp_path)
    default = _trace(cfg)
    assert default == _trace(replace(cfg, mix_unit="input_tokens"))
    rows = _trace(replace(cfg, mix_unit="row"))
    assert [r for r, _ in rows] != [r for r, _ in default]
    tokens = Counter()
    for physical, _ in default:
        for sid, ids in physical:
            tokens[sid] += len(ids)
        assert abs(tokens["z"] - tokens["a"]) <= 64
    for unit, reference in [(None, default), ("row", rows)]:
        changed = cfg.streams[1].model_copy(
            update={"message_mask": MessageMaskConfig(type_overrides={"thinking": 1.0})}
        )
        visible = _trace(replace(cfg, mix_unit=unit, streams=[cfg.streams[0], changed]))
        assert [r for r, _ in visible] == [r for r, _ in reference]
        assert sum(sum(n) for _, n in visible) > sum(sum(n) for _, n in reference)
    with pytest.raises(ValueError, match="mix_unit"), build(replace(cfg, mix_unit="loss_tokens")):
        pytest.fail("a fresh loss_tokens sampler must not reach ingestion")
