"""Finite quotas count source records before packing, global batching and rank placement."""

from collections import Counter
from contextlib import closing

import pytest
import torch

from tests.test_grain_plan import Text, plan, stream
from titaninfra.data.elastic_plan import place_rows
from titaninfra.data.grain_exposure import grain_exposure
from titaninfra.data.stream_exposure import exposure_report

# File positions, including the gaps left by rejected rows. Each valid text encodes
# its own source and physical index directly in the input and supervised tokens.
_ADMITTED = {"A": (0, 2, 3, 4, 6, 7, 8, 9, 10, 11), "B": (1, 2, 3, 5, 6)}
_WIDTH = {"A": 6, "B": 2}
_REQUEST = {"choose": (7, 3), "repeat": (1.5, 0.5)}
_SELECTED = {"choose": (7, 3), "repeat": (15, 3)}


def _sources(path, kind, *, second=None):
    sources = []
    for sid, base, count, quota in zip(("A", "B"), ("A", "a"), (12, 7), _REQUEST[kind], strict=True):
        payload = [chr(ord(base) + i) * (_WIDTH[sid] + 1) if i in _ADMITTED[sid] else "" for i in range(count)]
        if sid == "B" and second is not None:
            quota = second
        sources.append(stream(path, payload, sid, pack_strategy="no_pack", **{kind: quota}))
    return sources


def _preload(sources, *, dp=1, rank=0, shuffle=False):
    from titaninfra.data.token_dataloader import TokenTextDataLoader

    config = TokenTextDataLoader.Config(
        streams=[s.config for s in sources],
        shuffle=shuffle,
        shuffle_seed=17,
        stream_loss_ids=("A", "B"),
        gas=16 // dp,
    )
    return closing(
        TokenTextDataLoader(
            config,
            dp_world_size=dp,
            dp_rank=rank,
            tokenizer=Text(),
            max_context_length=6,
            num_tokens_per_microbatch=6,
        )
    )


def _report(streams, kind, steps, done, *, committed):
    rows = exposure_report(streams, steps=steps, completed_steps=done)["streams"]
    for sid, quota, selected in zip(("A", "B"), _REQUEST[kind], _SELECTED[kind], strict=True):
        row = rows[sid]
        capacity = len(_ADMITTED[sid])
        assert (row["unit"], row["policy"], row["estimated"]) == ("occurrences", "quota", False)
        assert (row["capacity"], row["quota"], row["planned"]) == (capacity, quota, selected)
        assert (row["committed"], row["remaining"], row["dropped"]) == (committed[sid], selected - committed[sid], 0)
        assert row["required_passes"] == selected / capacity
        assert row["committed_passes"] == committed[sid] / capacity
        assert row["coverage"] == committed[sid] / selected
        # Only A in the repeat recipe completes a full pass. Even when all
        # three B draws come first, the tenth A fits in the first 16 slots.
        assert row["first_exhaustion"] == (1 if kind == "repeat" and sid == "A" else None)
        assert row["expected_reuse"] == max(0, selected - capacity)


@pytest.mark.parametrize("kind", ["choose", "repeat"])
@pytest.mark.parametrize("shuffle", [False, True])
def test_same_admitted_records_before_packing(tmp_path, kind, shuffle):
    sources = _sources(tmp_path, kind)
    # A single exact Grain update costs 48 or 96 inputs. Preload counts slots
    # and needs one or two updates of 16, with an incomplete final update.
    grain = plan(sources, 6, 48 if kind == "choose" else 96, seed=17, shuffle=shuffle)
    step = grain.advance()
    with _preload(sources, shuffle=shuffle) as loader:
        quota = loader.quota_plan
        assert quota.steps == (1 if kind == "choose" else 2)
        assert quota.padding_rows == (6 if kind == "choose" else 14)
        assert [s.sid for s in quota.streams] == ["A", "B"]
        _report(grain_exposure(grain), kind, 1, 0, committed=Counter())
        _report(loader.stream_exposure(completed_steps=0, steps=quota.steps), kind, quota.steps, 0, committed=Counter())
        for source, expected in zip(quota.streams, _SELECTED[kind], strict=True):
            sid = source.sid
            usable = _ADMITTED[sid]
            assert source.source_records == len(usable) + 2
            assert sorted(source.admitted) == list(usable)
            assert source.exclusions == Counter(d.reason for d in grain.exclusions[sid]) == {"empty": 2}
            selected = tuple(d.occurrence for d in grain.selection[sid])
            assert selected == tuple(source.selected)
            assert len(selected) == source.packed_rows == expected
            assert [d.business_id for d in grain.selection[sid]] == [o.index for o in selected]
            first = min(expected, len(usable))
            assert [o.epoch for o in selected] == [0] * first + [1] * (expected - first)
            for subset in (selected[:first], selected[first:]):
                assert len({o.index for o in subset}) == len(subset)
                assert all(o.index in usable for o in subset)
            if not shuffle:
                assert [o.index for o in selected] == list((usable + usable)[:expected])

        for dp in (1, 8):
            ranks = place_rows(step, dp=dp)
            assert sorted(i for rank in ranks for wave in rank for i in wave if i is not None) == list(
                range(len(step.rows))
            )
        assert len(quota.rows) == len(grain.refs) == sum(_SELECTED[kind])
        for row, ref in zip(quota.rows, grain.refs, strict=True):
            (span,) = row.spans
            sid = quota.streams[row.stream].sid
            assert (span.occurrence, span.start, span.stop) == (ref.spans[0].occurrence, 0, _WIDTH[sid] + 1)
            assert sid == ref.row.stream_id and row.completed == 1
            token = ord("A" if sid == "A" else "a") + span.occurrence.index
            inputs, labels = row.item
            assert inputs["input"].tolist() == labels.tolist() == [token] * _WIDTH[sid]
        grain.ack(step)
        _report(grain_exposure(grain), kind, 1, 1, committed=dict(zip(("A", "B"), _SELECTED[kind], strict=True)))


def test_oversubscribed_choose_rejected_before_first_batch(tmp_path):
    sources = _sources(tmp_path, "choose", second=6)
    reason = r"selection shortfall B admitted=5 quota=6"
    with pytest.raises(ValueError, match=reason):
        plan(sources, 6, 48)
    with pytest.raises(ValueError, match=reason):
        _preload(sources)


def _physical_id(batch):
    live = ~batch.padding_mask
    owners = batch.model_kwargs["loss_kwargs"]["stream_ids"]
    assert owners[~live].eq(-1).all() and batch.labels[~live].eq(-100).all()
    if not live.any():
        assert batch.loss_token_counts.item() == 0
        return None
    token = int(batch.input[live][0])
    sid, index = ("A", token - ord("A")) if token < ord("a") else ("B", token - ord("a"))
    assert batch.input[live].tolist() == batch.labels[live].tolist() == [token] * _WIDTH[sid]
    assert owners[live].eq(int(sid == "B")).all()
    return sid, index


@pytest.mark.parametrize("kind", ["choose", "repeat"])
def test_preload_tail_and_resize_never_repeat_a_real_slot(tmp_path, kind):
    sources = _sources(tmp_path, kind)
    steps = 1 if kind == "choose" else 2
    with _preload(sources) as reference:
        expected = [_physical_id(next(reference)) for _ in range(16)]
        saved = reference.state_dict()
        assert saved["token_loader_version"] == 5
        if steps == 2:
            expected.extend(_physical_id(next(reference)) for _ in range(16))
        with pytest.raises(StopIteration):
            next(reference)
    real = [x for x in expected if x is not None]
    assert expected == real + [None] * (16 * steps - len(real))
    for sid, n in zip(("A", "B"), _SELECTED[kind], strict=True):
        assert [i for owner, i in real if owner == sid] == list((_ADMITTED[sid] * 2)[:n])

    ranks = []
    for rank in range(8):
        with _preload(sources, dp=8, rank=rank) as loader:
            batches = [_physical_id(next(loader)) for _ in range(2 * steps)]
            with pytest.raises(StopIteration):
                next(loader)
            ranks.append(batches)
            _report(
                loader.stream_exposure(completed_steps=steps, steps=steps),
                kind,
                steps,
                steps,
                committed=Counter(sid for sid, _ in real),
            )
        if steps == 2:
            with _preload(sources, dp=8, rank=rank) as restored:
                restored.load_state_dict(saved)
                _report(
                    restored.stream_exposure(completed_steps=1, steps=steps),
                    kind,
                    steps,
                    1,
                    committed=Counter(sid for sid, _ in real[:16]),
                )
                assert [_physical_id(next(restored)) for _ in range(2)] == batches[2:]
                with pytest.raises(StopIteration):
                    next(restored)
    assert [item for wave in zip(*ranks, strict=True) for item in wave] == expected


def test_shifted_fragments_and_dropped_suffix_do_not_count_twice(tmp_path):
    from titaninfra.data.preload_quota import build_quota_plan

    source = stream(tmp_path, ["ABCDEFG", "hi", "JKLMNO"], choose=3, pack_strategy="hard_truncate")
    quota = build_quota_plan(
        [source.config],
        Text(),
        None,
        seq_len=4,
        global_batch_size=2,
        shuffle=False,
        shuffle_seed=0,
    )
    expected = [
        ([(0, 0, 5)], "ABCDE", 0),
        ([(0, 5, 7), (1, 0, 2), (2, 0, 1)], "FGhiJ", 2),
        ([(2, 1, 6)], "KLMNO", 1),
    ]
    grain = plan([source], 4, 12)
    step = grain.advance()
    for row, ref, (spans, fragment, completed) in zip(quota.rows, grain.refs, expected, strict=True):
        for parts in (ref.spans, row.spans):
            assert [(s.occurrence.index, s.start, s.stop) for s in parts] == spans
        assert row.completed == completed
        for inputs, labels in (row.item, source.materialize(ref, 4, pad_id=0)):
            assert inputs["input"].tolist() == list(map(ord, fragment[:-1]))
            assert labels.tolist() == list(map(ord, fragment[1:]))
    grain.ack(step)
    assert grain.occurrences["a"]["trained"] == 3 and quota.steps == 2

    # A stricter Grain budget drops the last packed row. The first token of
    # source 2 was already a target, but its remaining five tokens never train.
    dropped = plan([source], 4, 8, mode="drop_last")
    dropped.ack(dropped.advance())
    tally = dropped.occurrences["a"]
    assert (tally["trained"], tally["partial_tokens"], tally["dropped"]) == (2, 1, 1)
    row = exposure_report(grain_exposure(dropped), steps=1, completed_steps=1)["streams"]["a"]
    assert (row["planned"], row["committed"], row["dropped"], row["remaining"]) == (3, 2, 1, 0)
    assert row["coverage"] == 2 / 3


def test_mixed_image_chat_and_text_keep_pixels_and_sparse_supervision(tmp_path):
    import json
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    from tests import test_grain_kimi_pipeline as kimi
    from titaninfra.config import StreamConfig
    from titaninfra.data.grain_packing import Stream
    from titaninfra.data.grain_sources import IndexedSource
    from titaninfra.data.preload_quota import build_quota_plan

    if not all(Path(name).is_file() for name in kimi.FILES):
        pytest.skip("Requires local Kimi-VL tokenizer assets")
    _, media = kimi.images(tmp_path)
    good = kimi.chat_row(media, ["a.png", "b.png"], "A")
    ids, labels = kimi.chat_oracle(good, (2, 3))
    width = len(ids) - 1
    long = kimi.chat_row(media, ["b.png", "a.png"], ("long answer " * width).strip())
    chat = tmp_path / "chat.parquet"
    pq.write_table(pa.table({"messages": [json.dumps(r["messages"]) for r in (long, good)]}), chat)
    plain = tmp_path / "plain.parquet"
    pq.write_table(pa.table({"text": ["甲 123 甲 456"]}), plain)
    text = [kimi.hf().bos_token_id, *kimi.encode("甲 123 甲 456"), kimi.hf().eos_token_id]
    streams = [
        StreamConfig(
            local=str(chat), stream_id="chat", tokenizer_name="kimi_vl", family="kimi_vl", choose=1, **kimi.CHAT
        ),
        StreamConfig(
            local=str(plain),
            stream_id="plain",
            tokenizer_name="kimi_vl",
            choose=1,
            add_bos_eos=True,
            pack_strategy="full_sample",
        ),
    ]
    sources = [
        Stream(cfg, IndexedSource.from_stream(cfg), tok, "kimi")
        for cfg, tok in zip(streams, (kimi.hf(), kimi.native()), strict=True)
    ]
    grain = plan(sources, width, width + len(text) - 1)
    grain.advance()
    quota = build_quota_plan(
        streams,
        kimi.native(),
        kimi.hf(),
        seq_len=width,
        global_batch_size=2,
        shuffle=False,
        shuffle_seed=0,
    )
    assert quota.streams[0].exclusions == {"overlength": 1}
    assert [doc.reason for doc in grain.exclusions["chat"]] == ["overlength"]
    assert len(grain.refs) == len(quota.rows) == 2
    for row, ref in zip(quota.rows, grain.refs, strict=True):
        chat_row = row.stream == 0
        assert row.spans[0].occurrence == ref.spans[0].occurrence
        assert ref.spans[0].occurrence.index == int(chat_row)
        expected, targets = (ids, labels) if chat_row else (text, text)
        tokens = len(expected) - 1
        inputs, actual = row.item
        other, shifted = sources[row.stream].materialize(ref, width, pad_id=0)
        assert inputs["input"].tolist() == other["input"][:tokens].tolist() == expected[:-1]
        assert actual.tolist() == shifted[:tokens].tolist() == targets[1:]
        if chat_row:
            assert row.loss_tokens == ref.row.loss_tokens == len(kimi.encode("A<|im_end|>")) < tokens
            assert torch.as_tensor(inputs["grid_thw"]).tolist() == [[1, 2, 4], [1, 6, 2]]
            assert torch.equal(inputs["pixel_values"], other["pixel_values"])
            rgb = torch.tensor([[1.0, -1.0, -1.0]] * 8 + [[-1.0, -1.0, 1.0]] * 12)
            assert torch.equal(inputs["pixel_values"], rgb.repeat_interleave(196, dim=1))
        else:
            assert row.loss_tokens == tokens and "pixel_values" not in inputs
